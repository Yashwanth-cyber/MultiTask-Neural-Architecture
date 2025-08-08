# training.py (Contextual Multi-Task NN with Task Embeddings & Rehearsal - FINAL FIX v4 - Log/Meta Fix)
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F # For softmax/activations, pad
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib
import os
import json
import numpy as np
import copy
import random
import time # For timing epochs

# --- Configuration & Paths ---
STATE_DIR = "ai_state_contextual" # NEW directory for this strategy
MODEL_STATE_FILENAME = "contextual_model_state.pt"
METADATA_FILENAME = "contextual_metadata.json"
PREPROCESSOR_SUBDIR = "preprocessors"
TARGET_SCALER_SUFFIX = "_target_scaler.joblib"
REHEARSAL_BUFFER_DIR = os.path.join(STATE_DIR, "rehearsal_buffer") # Directory for buffer data
TASK_MAP_FILENAME = "task_id_map.json" # To map task_id strings to integer indices

os.makedirs(STATE_DIR, exist_ok=True)
PREPROCESSOR_DIR_ABS = os.path.join(STATE_DIR, PREPROCESSOR_SUBDIR)
os.makedirs(PREPROCESSOR_DIR_ABS, exist_ok=True)
os.makedirs(REHEARSAL_BUFFER_DIR, exist_ok=True) # Create buffer directory
MODEL_STATE_PATH = os.path.join(STATE_DIR, MODEL_STATE_FILENAME)
METADATA_PATH = os.path.join(STATE_DIR, METADATA_FILENAME)
TASK_MAP_PATH = os.path.join(STATE_DIR, TASK_MAP_FILENAME)


# --- Constants ---
DATA_EMBEDDING_SIZE = 128 # Output size of input projectors
TASK_EMBEDDING_SIZE = 32 # Dimensionality of the learned task vectors
SHARED_HIDDEN_SIZES = [128, 64] # Backbone operates on concatenated embeddings
DROPOUT_RATE = 0.3
REHEARSAL_SAMPLES_PER_TASK = 50 # Default number of samples to save per task
BUFFER_BATCH_FRACTION = 0.25 # Default fraction of buffer tasks to use

# --- Model Definition (Contextual NN) ---
class ContextualMultiTaskNN(nn.Module):
    def __init__(self, num_tasks, data_embedding_size, task_embedding_size, shared_hidden_sizes, dropout_rate):
        super().__init__()
        self.num_tasks = num_tasks
        self.data_embedding_size = data_embedding_size
        self.task_embedding_size = task_embedding_size
        # Ensure num_tasks is at least 1 for nn.Embedding
        self.task_embeddings = nn.Embedding(max(1, num_tasks), task_embedding_size)
        self.input_projectors = nn.ModuleDict()
        backbone_input_size = data_embedding_size + task_embedding_size
        self.shared_backbone = nn.Sequential()
        in_dim = backbone_input_size
        # Ensure shared_hidden_sizes is iterable
        effective_shared_hidden_sizes = shared_hidden_sizes if shared_hidden_sizes else []
        for i, out_dim in enumerate(effective_shared_hidden_sizes):
            self.shared_backbone.add_module(f"shared_linear_{i}", nn.Linear(in_dim, out_dim))
            self.shared_backbone.add_module(f"shared_relu_{i}", nn.ReLU())
            self.shared_backbone.add_module(f"shared_dropout_{i}", nn.Dropout(dropout_rate))
            in_dim = out_dim
        self.shared_output_size = in_dim
        self.output_heads = nn.ModuleDict()

    # Forward pass expects a STACKED x_batch (potentially padded)
    def forward(self, x_batch, task_indices_batch, task_map_reverse):
        """
        Forward pass handling potentially mixed batches by processing sample-by-sample internally.
        Assumes x_batch is a single tensor (potentially padded). The padding will be ignored
        by the slicing implicitly done by selecting the correct projector.
        Requires task_map_reverse: {index: task_id_str} to select correct layers.
        """
        batch_size = x_batch.shape[0]
        outputs = [] # Store individual outputs

        # Ensure task_indices is a LongTensor on the correct device
        if not isinstance(task_indices_batch, torch.Tensor):
             task_indices_batch = torch.tensor(task_indices_batch, dtype=torch.long, device=x_batch.device)
        elif task_indices_batch.dtype != torch.long:
             task_indices_batch = task_indices_batch.long()
        # Ensure input data is FloatTensor
        if x_batch.dtype != torch.float32:
             x_batch = x_batch.to(torch.float32)


        # --- Process each sample in the batch ---
        for i in range(batch_size):
            x_sample_padded = x_batch[i].unsqueeze(0) # Shape (1, max_features_in_batch)
            task_index = task_indices_batch[i].item() # Get scalar index

            # 1. Get Task Embedding for this sample
            task_index_tensor = torch.tensor([task_index], dtype=torch.long, device=x_batch.device)
            # Clamp index to be within valid range for embeddings (0 to num_embeddings-1)
            task_index_tensor = torch.clamp(task_index_tensor, min=0, max=self.task_embeddings.num_embeddings - 1)
            t_embed = self.task_embeddings(task_index_tensor) # Shape: (1, task_embedding_size)

            # 2. Find Task ID string and Project Data
            task_id_str = task_map_reverse.get(task_index) # Use integer index directly
            if task_id_str is None:
                print(f"ERROR: Task index {task_index} not found in task_map_reverse: {list(task_map_reverse.keys())}")
                raise ValueError(f"Cannot find task ID string for task index {task_index}.")

            if task_id_str not in self.input_projectors:
                 print(f"ERROR: Cannot find input projector for task '{task_id_str}' (index {task_index}).")
                 print(f"Available projectors: {list(self.input_projectors.keys())}")
                 raise ValueError(f"Input projector missing for task '{task_id_str}'. Map/State inconsistent.")
            if task_id_str not in self.output_heads:
                 print(f"ERROR: Cannot find output head for task '{task_id_str}' (index {task_index}).")
                 print(f"Available heads: {list(self.output_heads.keys())}")
                 raise ValueError(f"Output head missing for task '{task_id_str}'. Map/State inconsistent.")

            current_projector = self.input_projectors[task_id_str]
            current_head = self.output_heads[task_id_str]

            # --- IMPORTANT: Use only the relevant part of the padded input ---
            original_feature_size = current_projector.in_features
            if x_sample_padded.shape[1] < original_feature_size:
                 raise RuntimeError(f"Padded input size ({x_sample_padded.shape[1]}) is smaller than expected feature size ({original_feature_size}) for task '{task_id_str}'. Check padding logic.")
            x_sample_original = x_sample_padded[:, :original_feature_size] # Slice off padding

            # Check dimensions *before* projection
            if x_sample_original.shape[1] != original_feature_size:
                 # This check should ideally be redundant if slicing is correct
                 raise RuntimeError(f"Internal Error: Sliced data vs projector size mismatch for sample {i}, task {task_id_str} ({x_sample_original.shape[1]} vs {original_feature_size})")

            d_embed = torch.relu(current_projector(x_sample_original)) # Shape: (1, data_embedding_size)

            # 3. Concatenate
            combined_embed = torch.cat([d_embed, t_embed], dim=1)

            # 4. Backbone
            shared_out = self.shared_backbone(combined_embed)

            # 5. Head
            prediction = current_head(shared_out)
            outputs.append(prediction)

        # Combine outputs for the batch
        if not outputs: # Handle case where batch might be empty or all samples failed
             print("Warning: No outputs generated in forward pass for this batch.")
             # Return an empty tensor with expected output dimension if possible
             # Find a representative output head to determine output size
             any_head = next(iter(self.output_heads.values()), None)
             out_dim = any_head.out_features if any_head else 1
             return torch.empty((0, out_dim), device=x_batch.device, dtype=torch.float32)

        final_output = torch.cat(outputs, dim=0) # Stack outputs along batch dim
        return final_output


    def get_backbone_features(self, data_embedding, task_embedding):
         """Helper for adaptation: Gets features after backbone. Takes PRE-COMPUTED embeddings."""
         # Check input dimensions
         if data_embedding.shape[1] != self.data_embedding_size: raise ValueError(f"Input data embedding size mismatch")
         if task_embedding.shape[1] != self.task_embedding_size: raise ValueError(f"Input task embedding size mismatch")
         # Ensure batch dimension exists
         if data_embedding.dim() == 1: data_embedding = data_embedding.unsqueeze(0)
         if task_embedding.dim() == 1: task_embedding = task_embedding.unsqueeze(0)
         # Handle broadcasting or batch mismatch
         if data_embedding.shape[0] != task_embedding.shape[0]:
              if task_embedding.shape[0] == 1: task_embedding = task_embedding.expand(data_embedding.shape[0], -1)
              else: raise ValueError("Batch sizes mismatch between data and task embeddings")

         combined_embed = torch.cat([data_embedding, task_embedding], dim=1)
         # Ensure backbone is in eval mode if dropout is present
         self.shared_backbone.eval()
         with torch.no_grad(): shared_out = self.shared_backbone(combined_embed)
         return shared_out

    def get_task_embedding(self, task_id_index):
        """Returns the learned embedding vector for a given task index."""
        if not isinstance(task_id_index, torch.Tensor):
            task_id_index = torch.tensor(task_id_index, dtype=torch.long)
        elif task_id_index.dtype != torch.long:
             task_id_index = task_id_index.long()

        # Clamp index to be within the valid range 0 to num_embeddings-1
        task_id_index = torch.clamp(task_id_index, min=0, max=self.task_embeddings.num_embeddings - 1)
        with torch.no_grad():
             return self.task_embeddings(task_id_index)


# --- Task ID Mapping ---
# Use globals carefully - ideally pass maps around
_TRAINING_TASK_MAP = {}
_TRAINING_TASK_MAP_REVERSE = {} # Ensure keys are integers for lookup

def load_task_map():
    global _TRAINING_TASK_MAP, _TRAINING_TASK_MAP_REVERSE
    if os.path.exists(TASK_MAP_PATH):
        try:
            with open(TASK_MAP_PATH, 'r') as f:
                 loaded_map = json.load(f)
            # Ensure map values are integers
            _TRAINING_TASK_MAP = {k: int(v) for k, v in loaded_map.items()}
            # Ensure reverse map keys are INTEGERS
            _TRAINING_TASK_MAP_REVERSE = {int(v): k for k, v in _TRAINING_TASK_MAP.items()}
            print(f"Loaded task map with {len(_TRAINING_TASK_MAP)} tasks.")
            return _TRAINING_TASK_MAP
        except Exception as e:
            print(f"Warning: Failed to load or parse task map '{TASK_MAP_PATH}': {e}")
            _TRAINING_TASK_MAP={}; _TRAINING_TASK_MAP_REVERSE={}; return {}
    print("Task map file not found. Initializing empty map.")
    _TRAINING_TASK_MAP={}; _TRAINING_TASK_MAP_REVERSE={}; return {}

def save_task_map(task_map):
    global _TRAINING_TASK_MAP, _TRAINING_TASK_MAP_REVERSE
    try:
        # Ensure task map values are appropriate before saving (should be ints)
        valid_task_map = {k: int(v) for k, v in task_map.items()}
        with open(TASK_MAP_PATH, 'w') as f: json.dump(valid_task_map, f, indent=4)
        _TRAINING_TASK_MAP = valid_task_map
        _TRAINING_TASK_MAP_REVERSE = {v: k for k, v in valid_task_map.items()} # v is already int
    except Exception as e: print(f"Error saving task map: {e}")

def get_or_create_task_index(task_id, task_map):
    global _TRAINING_TASK_MAP_REVERSE
    if task_id not in task_map:
        new_index = len(task_map)
        task_map[task_id] = new_index
        _TRAINING_TASK_MAP_REVERSE[new_index] = task_id # Add to reverse map immediately
        print(f"Assigned new index {new_index} to task '{task_id}'")
    # Return the index (should be an integer)
    return task_map[task_id]

# --- Loading/Saving State ---
def load_metadata():
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
                print(f"Loaded metadata for {len(metadata)} tasks.")
                return metadata
        except Exception as e: print(f"Warning: Metadata load failed ({e})."); return {}
    print("Metadata file not found. Initializing empty metadata.")
    return {}

def save_state(model, optimizer, metadata, task_map):
    # Ensure task map values are integers before saving metadata referring to them
    task_map = {k: int(v) for k, v in task_map.items()}
    # Prepare state dict
    state = {
        'task_embeddings_state_dict': model.task_embeddings.state_dict(),
        'input_projectors_state_dict': model.input_projectors.state_dict(),
        'shared_backbone_state_dict': model.shared_backbone.state_dict(),
        'output_heads_state_dict': model.output_heads.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'data_embedding_size': model.data_embedding_size,
        'task_embedding_size': model.task_embedding_size,
        'shared_output_size': model.shared_output_size,
        'num_tasks_trained': model.task_embeddings.num_embeddings # Save the number of embedding slots
    }
    try:
        torch.save(state, MODEL_STATE_PATH)
    except Exception as e:
        print(f"Error saving model state: {e}")
        return # Don't save metadata or task map if model save failed

    try:
        # Save metadata (ensure paths/values are serializable)
        with open(METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=4, default=str) # Use default=str for non-serializable types if any
        print(f"State saved successfully to '{STATE_DIR}'.")
    except Exception as e:
        print(f"Error saving metadata: {e}")

    save_task_map(task_map) # Save the task map

def load_model_and_optimizer(metadata=None, task_map=None):
    # --- Initialize variables ---
    model = None; optimizer = None
    data_emb_size = DATA_EMBEDDING_SIZE # Default
    task_emb_size = TASK_EMBEDDING_SIZE # Default
    shared_hidden = SHARED_HIDDEN_SIZES # Default
    num_tasks_in_checkpoint = 0 # How many task embeddings were saved
    checkpoint = None

    # --- Load metadata and task_map if not provided ---
    if metadata is None: metadata = load_metadata()
    if task_map is None: task_map = load_task_map() # Loads global _TRAINING_TASK_MAP

    # --- Load checkpoint if exists ---
    if os.path.exists(MODEL_STATE_PATH):
        try:
            checkpoint = torch.load(MODEL_STATE_PATH, map_location=torch.device('cpu'))
            # Load hyperparameters from checkpoint, falling back to defaults
            data_emb_size = checkpoint.get('data_embedding_size', data_emb_size)
            task_emb_size = checkpoint.get('task_embedding_size', task_emb_size)
            # shared_hidden = checkpoint.get('shared_hidden_sizes', shared_hidden) # Usually defined by constant
            num_tasks_in_checkpoint = checkpoint.get('num_tasks_trained', 0)
            print(f"Model state checkpoint found (trained for {num_tasks_in_checkpoint} tasks).")
            print(f"  Checkpoint Hyperparams: DataEmb={data_emb_size}, TaskEmb={task_emb_size}")
        except Exception as e:
            print(f"Warning: Model state load failed ({e}). Checkpoint might be corrupted.")
            checkpoint = None # Ensure checkpoint is None if loading failed
    else:
        print("No model state checkpoint found. Initializing new model.")

    # --- Determine required number of task embedding slots ---
    # Need enough slots for tasks in checkpoint AND tasks currently known in task_map
    num_tasks_in_map = len(task_map)
    effective_num_tasks = max(num_tasks_in_checkpoint, num_tasks_in_map, 1) # Need at least 1 slot

    # --- Initialize Model Structure ---
    model = ContextualMultiTaskNN(effective_num_tasks, data_emb_size, task_emb_size, shared_hidden, DROPOUT_RATE)
    print(f"Initialized model structure: MaxTasks={effective_num_tasks}, DataEmb={data_emb_size}, TaskEmb={task_emb_size}.")

    # --- Add Projectors/Heads based on Metadata ---
    # Ensures layers exist even if not in checkpoint (e.g., adding a task without retraining yet)
    for task_id, task_info in metadata.items():
        proc_size = task_info.get('processed_input_size')
        out_size = task_info.get('output_size')
        # Add input projector if defined in metadata and not already present
        if proc_size and task_id not in model.input_projectors:
            print(f"Initializing input projector for '{task_id}' from metadata ({proc_size} -> {data_emb_size}).")
            model.input_projectors[task_id] = nn.Linear(proc_size, data_emb_size)
        # Add output head if defined in metadata and not already present
        if out_size and task_id not in model.output_heads:
             print(f"Initializing output head for '{task_id}' from metadata ({model.shared_output_size} -> {out_size}).")
             model.output_heads[task_id] = nn.Linear(model.shared_output_size, out_size)

    # --- Load Weights from Checkpoint ---
    if checkpoint:
        print("Loading weights from checkpoint...")
        # 1. Task Embeddings (Handle Size Mismatch)
        if 'task_embeddings_state_dict' in checkpoint:
            saved_emb_state = checkpoint['task_embeddings_state_dict']
            # Check if saved state is valid
            if 'weight' not in saved_emb_state:
                 print("  ERROR: Invalid task embedding state dict found in checkpoint (missing 'weight'). Cannot load embeddings.")
            else:
                saved_num_tasks = saved_emb_state['weight'].shape[0]
                saved_emb_dim = saved_emb_state['weight'].shape[1]

                if saved_emb_dim != model.task_embedding_size:
                    print(f"  ERROR: Task embedding DIMENSION mismatch! Checkpoint={saved_emb_dim}, Model={model.task_embedding_size}. Cannot load embeddings.")
                elif saved_num_tasks != model.task_embeddings.num_embeddings:
                    print(f"  Resizing task embedding layer: Checkpoint={saved_num_tasks}, Model={model.task_embeddings.num_embeddings}")
                    # Create a new embedding layer with the target size
                    new_embedding = nn.Embedding(model.task_embeddings.num_embeddings, model.task_embedding_size)
                    # Copy the weights from the checkpoint for the common part
                    common_tasks = min(saved_num_tasks, model.task_embeddings.num_embeddings)
                    with torch.no_grad():
                        new_embedding.weight.data[:common_tasks] = saved_emb_state['weight'][:common_tasks]
                    model.task_embeddings = new_embedding # Replace the model's layer
                    print(f"  Copied weights for {common_tasks} tasks.")
                else:
                    # Sizes match exactly
                    model.task_embeddings.load_state_dict(saved_emb_state)
                    print("  Loaded task embeddings weights.")
        else:
             print("  Warning: 'task_embeddings_state_dict' not found in checkpoint.")

        # 2. Input Projectors (Load non-strictly)
        if 'input_projectors_state_dict' in checkpoint:
            try:
                # strict=False allows loading even if some tasks are missing/new
                missing_keys, unexpected_keys = model.input_projectors.load_state_dict(checkpoint['input_projectors_state_dict'], strict=False)
                if unexpected_keys: print(f"  Warning: Unexpected keys in input_projectors_state_dict: {unexpected_keys}")
                if missing_keys: print(f"  Info: Missing keys in input_projectors (likely new tasks): {missing_keys}")
                print("  Loaded input projectors weights (non-strict).")
            except Exception as e: print(f"  Warning: Error loading input projectors state dict ({e}).")
        else:
            print("  Warning: 'input_projectors_state_dict' not found in checkpoint.")


        # 3. Shared Backbone (Try strict, fallback to non-strict)
        if 'shared_backbone_state_dict' in checkpoint:
            try:
                model.shared_backbone.load_state_dict(checkpoint['shared_backbone_state_dict'], strict=True)
                print("  Loaded shared backbone weights (strict).")
            except RuntimeError as e: # Often indicates architecture mismatch
                print(f"  Warning: Strict loading of backbone failed ({e}). Trying non-strict.")
                try:
                     missing_keys, unexpected_keys = model.shared_backbone.load_state_dict(checkpoint['shared_backbone_state_dict'], strict=False)
                     if unexpected_keys: print(f"    Warning: Unexpected keys in backbone_state_dict: {unexpected_keys}")
                     if missing_keys: print(f"    Warning: Missing keys in backbone: {missing_keys}")
                     print("  Loaded shared backbone weights (non-strict).")
                except Exception as e2: print(f"  ERROR: Non-strict loading of backbone also failed ({e2}). Backbone might be randomly initialized.")
            except Exception as e: print(f"  Warning: Error loading shared backbone state dict ({e}).")
        else:
            print("  Warning: 'shared_backbone_state_dict' not found in checkpoint.")

        # 4. Output Heads (Load non-strictly)
        if 'output_heads_state_dict' in checkpoint:
             try:
                 missing_keys, unexpected_keys = model.output_heads.load_state_dict(checkpoint['output_heads_state_dict'], strict=False)
                 if unexpected_keys: print(f"  Warning: Unexpected keys in output_heads_state_dict: {unexpected_keys}")
                 if missing_keys: print(f"  Info: Missing keys in output_heads (likely new tasks): {missing_keys}")
                 print("  Loaded output heads weights (non-strict).")
             except Exception as e: print(f"  Warning: Error loading output heads state dict ({e}).")
        else:
             print("  Warning: 'output_heads_state_dict' not found in checkpoint.")

        # 5. Load shared_output_size from checkpoint if saved (more reliable than re-calculating)
        model.shared_output_size = checkpoint.get('shared_output_size', model.shared_output_size)
        print(f"  Using shared_output_size: {model.shared_output_size}")

    # --- Initialize or Load Optimizer ---
    # Initialize optimizer AFTER potential model resizing (e.g., task embeddings)
    # Use a placeholder LR, it will be set correctly before training starts
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    if checkpoint and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("Loaded optimizer state.")
            # Optionally, adjust learning rates based on loaded state vs desired config later
        except Exception as e:
            print(f"Warning: Optimizer state load failed ({e}). Initializing new optimizer.")
            optimizer = optim.Adam(model.parameters(), lr=1e-4) # Re-initialize
    else:
        print("No optimizer state found in checkpoint or no checkpoint. Initializing new optimizer.")

    return model, optimizer


# --- Preprocessing Utilities ---
def create_fit_save_preprocessor(df_train, target_col, task_id):
    # Identify numeric and categorical features, EXCLUDING the target column
    numeric_features = df_train.select_dtypes(include=np.number).columns.tolist()
    categorical_features = df_train.select_dtypes(include=['object', 'category']).columns.tolist()

    # Explicitly remove target column from feature lists
    if target_col in numeric_features: numeric_features.remove(target_col)
    if target_col in categorical_features: categorical_features.remove(target_col)

    # Store all feature names that will be used by the preprocessor
    feature_cols = numeric_features + categorical_features
    if not feature_cols:
        print(f"ERROR: No features identified for task '{task_id}' after excluding target '{target_col}'. Check data types.")
        return None, [], 0, None

    # Define transformers
    transformers = []
    if numeric_features:
        transformers.append(('num', StandardScaler(), numeric_features))
    if categorical_features:
        # Use sparse_output=False for dense output compatible with PyTorch Linear layers
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=0.01), categorical_features)) # Added min_frequency

    # Create and fit the preprocessor
    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop', verbose_feature_names_out=False) # Simplify names
    X_train_features = df_train[feature_cols] # Select only the feature columns

    try:
        preprocessor.fit(X_train_features)
        # Transform a sample to get the processed size
        temp_processed = preprocessor.transform(X_train_features.head(1))
        processed_input_size = temp_processed.shape[1]
        processed_feature_names = preprocessor.get_feature_names_out() # Get names after transform

        # Save the fitted preprocessor
        preprocessor_path = os.path.join(PREPROCESSOR_DIR_ABS, f"task_{task_id}_preprocessor.joblib")
        joblib.dump(preprocessor, preprocessor_path)
        print(f"Feature preprocessor fitted for '{task_id}' ({processed_input_size} features). Saved to '{preprocessor_path}'.")
        # print(f"  Processed feature names (sample): {list(processed_feature_names[:10])}...") # Optional: print sample names
        return preprocessor, feature_cols, processed_input_size, preprocessor_path
    except ValueError as e:
         # Handle cases like 'No features found' more gracefully if they reach here
         if "No features were selected" in str(e):
              print(f"Error fitting preprocessor for '{task_id}': No features were selected. Check data types and feature lists.")
         else:
              print(f"Error fitting/saving feature preprocessor for '{task_id}': {e}")
         return None, feature_cols, 0, None
    except Exception as e:
        print(f"Error fitting/saving feature preprocessor for '{task_id}': {e}")
        return None, feature_cols, 0, None


def fit_save_target_scaler(y_series, task_id):
    # Ensure y_series is numeric
    if not pd.api.types.is_numeric_dtype(y_series):
        print(f"Error: Target column for task '{task_id}' is not numeric. Cannot fit scaler.")
        return None, None
    try:
        scaler = StandardScaler()
        # Reshape for scaler: needs 2D array (n_samples, 1)
        y_reshaped = y_series.values.reshape(-1, 1)
        scaler.fit(y_reshaped)
        # Save the scaler
        scaler_path = os.path.join(PREPROCESSOR_DIR_ABS, f"task_{task_id}{TARGET_SCALER_SUFFIX}")
        joblib.dump(scaler, scaler_path)
        print(f"Target scaler fitted and saved for task '{task_id}'.")
        return scaler, scaler_path
    except Exception as e:
        print(f"Error fitting/saving target scaler for task '{task_id}': {e}")
        return None, None


# --- Rehearsal Buffer Utilities ---
def save_rehearsal_data(df_sample, task_id):
    filepath = os.path.join(REHEARSAL_BUFFER_DIR, f"buffer_{task_id}.csv")
    try:
        # Ensure index is not saved into the csv file
        df_sample.to_csv(filepath, index=False)
        print(f"Saved {len(df_sample)} samples to buffer for task '{task_id}'.")
    except Exception as e: print(f"Error saving rehearsal data for task '{task_id}': {e}")

def load_rehearsal_buffer(exclude_task_id=None):
    buffer_data = {}
    print("Loading rehearsal buffer...")
    if not os.path.isdir(REHEARSAL_BUFFER_DIR):
         print(f"Rehearsal buffer directory not found: '{REHEARSAL_BUFFER_DIR}'")
         return buffer_data

    try:
        buffer_files = [f for f in os.listdir(REHEARSAL_BUFFER_DIR) if f.startswith("buffer_") and f.endswith(".csv")]
        loaded_tasks = []
        for filename in buffer_files:
            task_id_from_file = filename.replace("buffer_", "").replace(".csv", "")
            if task_id_from_file == exclude_task_id:
                # print(f"  Skipping buffer for current task: {task_id_from_file}") # Less verbose
                continue

            filepath = os.path.join(REHEARSAL_BUFFER_DIR, filename)
            try:
                df = pd.read_csv(filepath)
                if not df.empty:
                    buffer_data[task_id_from_file] = df
                    loaded_tasks.append(task_id_from_file)
                else:
                     print(f"  Warning: Buffer file is empty: {filename}")
            except pd.errors.EmptyDataError:
                 print(f"  Warning: Buffer file is empty: {filename}")
            except Exception as e: print(f"  Warning: Could not load buffer file {filename}: {e}")

    except Exception as e: print(f"Error accessing buffer directory '{REHEARSAL_BUFFER_DIR}': {e}")

    if loaded_tasks: print(f"Found buffer data for {len(buffer_data)} previous tasks: {loaded_tasks}")
    else: print("No valid buffer data found for previous tasks.")
    return buffer_data

# --- Custom Dataset for Rehearsal ---
class MixedRehearsalDataset(Dataset):
    def __init__(self, current_task_tensors, current_task_id_index, buffer_tensors, task_map):
        self.all_data = []
        current_X, current_y = current_task_tensors

        # Add current task data
        if isinstance(current_X, torch.Tensor) and isinstance(current_y, torch.Tensor):
            for i in range(len(current_X)):
                # Ensure y has at least one dimension for consistency
                y_sample = current_y[i]
                if y_sample.ndim == 0: y_sample = y_sample.unsqueeze(0)
                self.all_data.append((current_X[i], y_sample, current_task_id_index))
        else:
             print("Warning: Current task tensors are not valid tensors.")

        # Add buffer data
        for task_id, (X_buf, y_buf) in buffer_tensors.items():
            buf_task_index = task_map.get(task_id) # Get index from map
            if buf_task_index is not None: # Check if task exists in map
                 if isinstance(X_buf, torch.Tensor) and isinstance(y_buf, torch.Tensor):
                      for i in range(len(X_buf)):
                           # Ensure y has at least one dimension
                           y_sample_buf = y_buf[i]
                           if y_sample_buf.ndim == 0: y_sample_buf = y_sample_buf.unsqueeze(0)
                           self.all_data.append((X_buf[i], y_sample_buf, buf_task_index)) # Use integer index
                 else:
                      print(f"Warning: Buffer tensors for task '{task_id}' are not valid.")
            else:
                 print(f"Warning: Task ID '{task_id}' from buffer not found in current task map. Skipping.")

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        # Returns (x_tensor, y_tensor, task_index_int)
        # y_tensor will have shape [1] or [num_classes] potentially
        return self.all_data[idx]

# --- Custom Collate Function with Padding ---
def custom_collate_fn_padding(batch):
    """
    Collate function that pads 'X' tensors to the maximum feature size in the batch.
    Assumes batch is a list of tuples: [(X_1, y_1, task_idx_1), (X_2, y_2, task_idx_2), ...]
    where X_i is 1D (features,), y_i is 0D or 1D.
    """
    # Separate data, targets, and task indices
    x_samples = [item[0] for item in batch]
    y_samples = [item[1] for item in batch] # y_samples are tensors now, likely shape [1]
    task_indices = [item[2] for item in batch]

    # --- Pad X tensors ---
    max_len = 0
    valid_x_indices = [i for i, x in enumerate(x_samples) if isinstance(x, torch.Tensor)]
    if not valid_x_indices: # Handle empty or all-invalid batch
         return torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.long)

    for i in valid_x_indices:
        max_len = max(max_len, x_samples[i].shape[0]) # x is 1D: (features,)

    padded_x_samples = []
    for i, x in enumerate(x_samples):
        if i in valid_x_indices:
            pad_len = max_len - x.shape[0]
            if pad_len > 0:
                # Pad 1D tensor (features,) with pad=(0, pad_len) -> 0 before, pad_len after
                padded_x = F.pad(x, (0, pad_len), "constant", 0)
            else: # pad_len <= 0
                 padded_x = x
            padded_x_samples.append(padded_x)
        else:
            # Handle the non-tensor case - append a tensor of zeros
            print(f"Warning: Handling non-tensor X in collation by creating zero tensor of max_len")
            padded_x_samples.append(torch.zeros(max_len))

    # Stack the padded X tensors
    try:
      batch_x = torch.stack(padded_x_samples, dim=0) # Shape: (batch_size, max_len)
    except RuntimeError as e:
       print(f"Error stacking padded X tensors: {e}")
       for i, p_x in enumerate(padded_x_samples): print(f"  Padded X sample {i} shape: {p_x.shape}")
       raise e # Re-raise the error after printing info

    # --- Stack Y tensors and Task Indices ---
    # y_samples should already be tensors (likely shape [1]) due to Dataset modification
    try:
        # Stacking list of [1] tensors -> results in (batch_size, 1) tensor
        batch_y = torch.stack(y_samples, dim=0)
    except RuntimeError as e:
         print(f"Error stacking Y tensors: {e}")
         for i, y_p in enumerate(y_samples): print(f"  Y sample {i} shape: {y_p.shape}, dtype: {y_p.dtype}")
         # Fallback: return as list if stacking fails? Or raise error?
         raise e

    # Stack task indices (should always be integers/longs)
    batch_task_indices = torch.tensor(task_indices, dtype=torch.long) # Shape: (batch_size,)

    # Squeeze y batch if necessary (e.g., if loss function expects (N,) instead of (N, 1))
    # This depends on the loss function used later. Let's keep it (N, 1) for now.
    # if batch_y.shape[-1] == 1:
    #      batch_y = batch_y.squeeze(-1)

    return batch_x, batch_y, batch_task_indices


# --- Training Function (Contextual NN + Rehearsal) ---
def train_task(dataset_filepath, target_variable_name, task_id,
               test_split_ratio=0.2, validation_split_ratio=0.15,
               epochs=50, batch_size=32, # Smaller batch size might be needed with padding
               base_learning_rate=1e-4, backbone_lr_scale=0.1, task_emb_lr_scale=0.5,
               weight_decay=1e-5, early_stopping_patience=10,
               rehearsal_samples=REHEARSAL_SAMPLES_PER_TASK,
               buffer_load_fraction=BUFFER_BATCH_FRACTION): # Use constant default

    global _TRAINING_TASK_MAP, _TRAINING_TASK_MAP_REVERSE # Use global maps

    print(f"\n===== Training Task: {task_id} (Contextual / Rehearsal) =====")
    print(f"Params: BaseLR={base_learning_rate}, BackboneScale={backbone_lr_scale}, TaskEmbScale={task_emb_lr_scale}, WeightDecay={weight_decay}")
    print(f"Data: Epochs={epochs}, BatchSize={batch_size}, Patience={early_stopping_patience}, RehearsalSamples={rehearsal_samples}, BufferFraction={buffer_load_fraction}")

    # --- Device Selection ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load/Prep CURRENT Task Data ---
    try:
        df = pd.read_csv(dataset_filepath)
        if df.empty or target_variable_name not in df.columns:
             # Try case-insensitive match for target column
             target_col_found = None
             for col in df.columns:
                  if col.lower() == target_variable_name.lower():
                       target_col_found = col
                       break
             if target_col_found:
                  print(f"Warning: Target column '{target_variable_name}' not found exactly. Using case-insensitive match: '{target_col_found}'.")
                  target_variable_name = target_col_found
             else:
                  raise ValueError(f"Target column '{target_variable_name}' not found in dataset columns: {list(df.columns)}")

        if df.empty: raise ValueError("Data empty after loading.")

        print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns. Target: '{target_variable_name}'")
        # Basic NaN handling (consider more sophisticated methods if needed)
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                     fill_val = df[col].median()
                     if pd.isna(fill_val): fill_val = 0 # Handle case where median is NaN
                     df[col] = df[col].fillna(fill_val)
                else:
                     # Try mode, fallback to 'Unknown'
                     try:
                          fill_val = df[col].mode()[0]
                     except IndexError:
                          fill_val = 'Unknown'
                     df[col] = df[col].fillna(fill_val)
        print("NaN handling complete.")
    except FileNotFoundError: print(f"Error: Dataset file not found at '{dataset_filepath}'. Aborting task."); return
    except Exception as e: print(f"Error loading/preparing dataset: {e}. Aborting task."); return

    # --- 2. Split CURRENT Task Data ---
    df_train, df_val, df_test = None, None, None # Initialize
    try:
        stratify_col = None
        # Attempt stratification only if target exists, is suitable type, and has enough samples per class
        if target_variable_name in df.columns:
             target_series = df[target_variable_name]
             is_stratify_candidate = (target_series.nunique() < 20 and not pd.api.types.is_float_dtype(target_series)) \
                                     or pd.api.types.is_categorical_dtype(target_series)

             if is_stratify_candidate:
                 counts = target_series.value_counts()
                 # Need at least 2 samples per class for train/test split, maybe more for train/val/test
                 min_samples_required = max(2, int(1 / test_split_ratio) if test_split_ratio > 0 else 2)
                 if all(counts >= min_samples_required):
                     stratify_col = target_series
                     print(f"Attempting stratification on target '{target_variable_name}'.")
                 else:
                     print(f"Warning: Low sample count for some classes in '{target_variable_name}'. Skipping stratification.")
        else:
             print(f"Warning: Target column '{target_variable_name}' not found for stratification check.")


        # Split test set first
        df_train_val, df_test = train_test_split(df, test_size=test_split_ratio, random_state=42,
                                                 stratify=stratify_col)

        # Adjust validation ratio based on the remaining data
        val_ratio_adj = 0
        if (1.0 - test_split_ratio) > 1e-6: # Avoid division by zero or near-zero
             val_ratio_adj = validation_split_ratio / (1.0 - test_split_ratio)

        # Split train/validation
        stratify_col_tv = None
        if stratify_col is not None and target_variable_name in df_train_val.columns:
            counts_tv = df_train_val[target_variable_name].value_counts()
            if all(counts_tv >= 2): # Need at least 2 samples per class for train/val split
                stratify_col_tv = df_train_val[target_variable_name]
            else:
                print("Warning: Low sample count for some classes in train/val split. Skipping stratification for val.")

        if val_ratio_adj <= 1e-6 or val_ratio_adj >= 1.0 or len(df_train_val) < 2:
            print("Warning: Not enough data or invalid ratio for validation split. Validation set will be empty.")
            df_train, df_val = df_train_val, pd.DataFrame(columns=df_train_val.columns)
        else:
            df_train, df_val = train_test_split(df_train_val, test_size=val_ratio_adj, random_state=42,
                                                stratify=stratify_col_tv)

        print(f"Current task data split: {len(df_train)} train, {len(df_val)} validation, {len(df_test)} test")
    except Exception as e:
        print(f"Error during data splitting: {e}. Check ratios and data size.")
        # Fallback: Use most data for training, small test set, no validation
        df_train = df.sample(frac=0.9, random_state=42)
        df_test = df.drop(df_train.index)
        df_val = pd.DataFrame(columns=df.columns)
        print(f"Fallback split: {len(df_train)} train, {len(df_val)} validation, {len(df_test)} test")


    # --- 3. Feature Preprocessing (Fit for CURRENT task) ---
    preprocessor, feature_names, current_processed_input_size, preprocessor_path = \
        create_fit_save_preprocessor(df_train.copy(), target_variable_name, task_id) # Use copy to avoid modifying df_train
    if preprocessor is None: print(f"Feature preprocessing failed for task {task_id}. Aborting task."); return

    # --- 4. Load State (Model, Metadata, Task Map) ---
    metadata = load_metadata()
    _TRAINING_TASK_MAP = load_task_map() # Load global map
    current_task_index = get_or_create_task_index(task_id, _TRAINING_TASK_MAP) # Updates global map if new task
    _TRAINING_TASK_MAP_REVERSE = {v: k for k, v in _TRAINING_TASK_MAP.items()} # Update reverse map (ensure keys are int)

    model, optimizer = load_model_and_optimizer(metadata, _TRAINING_TASK_MAP) # Pass map for sizing and layer loading
    if model is None: print("Model loading/initialization failed. Aborting task."); return
    model.to(device) # Move model to appropriate device
    print(f"Model '{MODEL_STATE_FILENAME}' loaded/initialized on {device}.")


    # --- 5. Target Prep & Scaling (for CURRENT task) ---
    y_train_series=df_train[target_variable_name]; y_val_series=df_val[target_variable_name]; y_test_series=df_test[target_variable_name]
    task_type='regression'; output_size=1; criterion=nn.MSELoss(); label_map=None; y_scaler=None; y_scaler_path=None; loss_criterion_val=nn.MSELoss()

    # Determine task type based on target dtype and unique values
    is_classification = False
    if pd.api.types.is_string_dtype(y_train_series) or pd.api.types.is_categorical_dtype(y_train_series):
        is_classification = True
    # Also consider integer type with few unique values as classification
    elif pd.api.types.is_integer_dtype(y_train_series) and y_train_series.nunique() < 20: # Relaxed threshold slightly
        is_classification = True

    if is_classification:
        task_type='classification'
        # Factorize training labels (sort for consistent mapping)
        y_train_numeric, train_labels = pd.factorize(y_train_series, sort=True)
        label_map = {i: str(L) for i, L in enumerate(train_labels)} # Ensure labels are strings {index: LabelName}
        output_size = len(train_labels)
        print(f"Task type: Classification. Labels: {label_map}")

        # Map validation and test labels using the train map
        test_label_map = {str(L): i for i, L in label_map.items()} # {LabelName: index}
        y_val_numeric = y_val_series.astype(str).map(test_label_map).fillna(-1).astype(int) if len(df_val) > 0 else np.array([], dtype=int)
        y_test_numeric = y_test_series.astype(str).map(test_label_map).fillna(-1).astype(int)

        # Convert targets to tensors
        y_train_tensor = torch.tensor(y_train_numeric, dtype=torch.long) # (N_train,)
        y_val_tensor = torch.tensor(y_val_numeric, dtype=torch.long) # (N_val,)
        y_test_tensor = torch.tensor(y_test_numeric, dtype=torch.long) # (N_test,)

        # Define loss function for classification
        criterion = nn.CrossEntropyLoss(ignore_index=-1) # Ignore -1 index from fillna
        loss_criterion_val = criterion # Use same loss for validation
    else: # Regression
        task_type='regression'
        output_size = 1
        print(f"Task type: Regression.")
        try:
            # Convert to numeric, coercing errors (NaN handling should minimize errors)
            y_train_numeric=pd.to_numeric(y_train_series, errors='coerce')
            y_val_numeric=pd.to_numeric(y_val_series, errors='coerce') if len(df_val)>0 else pd.Series(dtype=float)
            y_test_numeric=pd.to_numeric(y_test_series, errors='coerce')

            # Check if conversion introduced NaNs (should not happen if NaN handling was effective)
            if y_train_numeric.isnull().any(): raise ValueError("NaNs found in target column after numeric conversion.")

            # Fit and save target scaler based on training data
            y_scaler, y_scaler_path=fit_save_target_scaler(y_train_numeric, task_id)
            if y_scaler is None: raise ValueError("Target scaler fitting/saving failed.")

            # Scale targets (scaler expects 2D input)
            y_train_scaled=y_scaler.transform(y_train_numeric.values.reshape(-1, 1))
            y_val_scaled=y_scaler.transform(y_val_numeric.values.reshape(-1, 1)) if len(df_val)>0 else np.array([]).reshape(0, 1)

            # Convert targets to tensors
            y_train_tensor=torch.tensor(y_train_scaled, dtype=torch.float32) # Keep shape (N, 1) for consistency
            y_val_tensor=torch.tensor(y_val_scaled, dtype=torch.float32) if len(df_val)>0 else torch.empty((0, 1), dtype=torch.float32)

            # Test tensor remains unscaled for evaluation (use original values)
            y_test_tensor=torch.tensor(y_test_numeric.values, dtype=torch.float32) # (N_test,) original scale

            # Define loss function for regression
            criterion = nn.MSELoss()
            loss_criterion_val = criterion # Use same loss for validation

        except ValueError as e: print(f"Target Prep Error (Regression): {e}. Aborting task."); return
        except Exception as e: print(f"Unexpected error during regression target prep: {e}. Aborting task."); return
    print(f"Target preparation complete. Task Type: {task_type}, Output Size: {output_size}")


    # --- 6. Adapt Model Architecture (Ensure layers exist for CURRENT task) ---
    optimizer_needs_reset = False # Flag to reset optimizer if architecture changes significantly
    # Check if Task Embedding layer needs resizing (e.g., new task added)
    required_embedding_size = max(list(_TRAINING_TASK_MAP.values()) + [-1]) + 1 if _TRAINING_TASK_MAP else 1 # Handle empty map
    if model.task_embeddings.num_embeddings < required_embedding_size:
         print(f"Resizing task embedding layer: {model.task_embeddings.num_embeddings} -> {required_embedding_size}")
         current_device = model.task_embeddings.weight.device # Keep track of device
         new_embedding = nn.Embedding(required_embedding_size, model.task_embedding_size, device=current_device)
         # Copy old weights
         n_common = min(model.task_embeddings.num_embeddings, required_embedding_size)
         with torch.no_grad():
             new_embedding.weight.data[:n_common] = model.task_embeddings.weight.data[:n_common]
         model.task_embeddings = new_embedding # Replace layer in the model
         optimizer_needs_reset = True # Optimizer needs re-initialization
         print("  Task embedding layer resized.")

    # Check and add/replace Input Projector and Output Head for the current task
    new_layers_added = False
    # Input Projector
    if task_id not in model.input_projectors:
        print(f"Adding input projector for task '{task_id}' ({current_processed_input_size} -> {model.data_embedding_size})")
        model.input_projectors[task_id] = nn.Linear(current_processed_input_size, model.data_embedding_size).to(device)
        new_layers_added = True
    elif model.input_projectors[task_id].in_features != current_processed_input_size:
        print(f"ERROR: Input feature size mismatch for existing task '{task_id}'!")
        print(f"  Expected: {model.input_projectors[task_id].in_features}, Found: {current_processed_input_size}")
        print(f"  This suggests the features or preprocessing for this task have changed.")
        print(f"  Aborting training for this task.")
        return # Stop training this task to avoid errors

    # Output Head
    if task_id not in model.output_heads:
        print(f"Adding output head for task '{task_id}' ({model.shared_output_size} -> {output_size})")
        model.output_heads[task_id] = nn.Linear(model.shared_output_size, output_size).to(device)
        new_layers_added = True
    elif model.output_heads[task_id].out_features != output_size:
         print(f"Warning: Output size mismatch for existing task '{task_id}'. Replacing head.")
         print(f"  Old size: {model.output_heads[task_id].out_features}, New size: {output_size}")
         model.output_heads[task_id] = nn.Linear(model.shared_output_size, output_size).to(device)
         new_layers_added = True # Treat replacement as adding new layers for optimizer reset

    # Re-initialize optimizer if embeddings were resized or new layers were added
    if new_layers_added or optimizer_needs_reset:
        print("Optimizer state potentially outdated due to architectural changes. Re-initializing optimizer with differential LRs.")
        optimizer = optim.Adam([
            {'params': model.shared_backbone.parameters(), 'lr': base_learning_rate * backbone_lr_scale},
            {'params': model.task_embeddings.parameters(), 'lr': base_learning_rate * task_emb_lr_scale},
            {'params': model.input_projectors.parameters(), 'lr': base_learning_rate}, # Includes new/existing projectors
            {'params': model.output_heads.parameters(), 'lr': base_learning_rate}      # Includes new/existing heads
            ], weight_decay=weight_decay)
        print("Optimizer re-initialized.")
    else:
        # If architecture didn't change significantly, just update LR in existing optimizer groups
        print("Applying differential LRs to existing optimizer state...")
        try:
            # Ensure optimizer has enough param groups (might not if loaded from old state)
            if len(optimizer.param_groups) >= 4:
                optimizer.param_groups[0]['lr'] = base_learning_rate * backbone_lr_scale # Backbone
                optimizer.param_groups[1]['lr'] = base_learning_rate * task_emb_lr_scale # Task Embeddings
                optimizer.param_groups[2]['lr'] = base_learning_rate                   # Input Projectors
                optimizer.param_groups[3]['lr'] = base_learning_rate                   # Output Heads
                print("Optimizer learning rates updated.")
            else:
                 print("Warning: Optimizer has fewer parameter groups than expected. Re-initializing.")
                 raise ValueError("Incorrect number of parameter groups.")
        except Exception as e:
            print(f"Warning: Error updating optimizer LRs ({e}). Re-initializing optimizer.")
            optimizer = optim.Adam([
                {'params': model.shared_backbone.parameters(), 'lr': base_learning_rate * backbone_lr_scale},
                {'params': model.task_embeddings.parameters(), 'lr': base_learning_rate * task_emb_lr_scale},
                {'params': model.input_projectors.parameters(), 'lr': base_learning_rate},
                {'params': model.output_heads.parameters(), 'lr': base_learning_rate}
                ], weight_decay=weight_decay)
    print(f"Optimizer LRs: Backbone={optimizer.param_groups[0]['lr']:.2g}, TaskEmb={optimizer.param_groups[1]['lr']:.2g}, Proj={optimizer.param_groups[2]['lr']:.2g}, Heads={optimizer.param_groups[3]['lr']:.2g}")


    # --- 7. Prepare CURRENT Task Tensors ---
    try:
        # Use the fitted preprocessor and original feature names
        X_train_p = preprocessor.transform(df_train[feature_names])
        # Handle empty validation set
        X_val_p = preprocessor.transform(df_val[feature_names]) if len(df_val) > 0 else np.array([]).reshape(0, current_processed_input_size)
        X_test_p = preprocessor.transform(df_test[feature_names])

        # Convert to tensors
        X_train_t = torch.tensor(X_train_p, dtype=torch.float32)
        # Create empty tensor if val set is empty, otherwise convert
        X_val_t = torch.tensor(X_val_p, dtype=torch.float32) if len(df_val) > 0 else torch.empty((0, current_processed_input_size), dtype=torch.float32)
        X_test_t = torch.tensor(X_test_p, dtype=torch.float32)
        print("Created tensors for current task data.")
    except Exception as e: print(f"Error creating current task tensors: {e}. Aborting task."); return


    # --- 8. Load Rehearsal Buffer & Prepare Buffer Tensors ---
    buffer_data_loaded = load_rehearsal_buffer(exclude_task_id=task_id)
    buffer_tensors = {}
    tasks_to_load = list(buffer_data_loaded.keys())

    # --- Filter tasks based on available metadata BEFORE processing ---
    tasks_with_metadata = []
    print("Checking metadata availability for buffer tasks...")
    if not metadata:
        print("  Warning: Metadata dictionary is empty. Cannot use any rehearsal data.")
        tasks_to_load = [] # Clear tasks to load if metadata is missing entirely
    else:
        for buf_task_id in tasks_to_load:
            if buf_task_id in metadata:
                # Additional check: ensure the task is also in the current task map
                if buf_task_id in _TRAINING_TASK_MAP:
                     tasks_with_metadata.append(buf_task_id)
                else:
                     print(f"  Info: Metadata found for buffer task '{buf_task_id}', but it's not in the current task map. Excluding.")
            else:
                print(f"  Warning: Metadata not found for buffer task '{buf_task_id}'. This task will be excluded from rehearsal.")
    # Use only tasks that have metadata and are in the map going forward
    tasks_to_load = tasks_with_metadata
    # --- END Filter ---

    # Apply buffer fraction sampling if needed (only on tasks with metadata)
    if buffer_load_fraction < 1.0 and tasks_to_load:
        num_tasks_to_sample = max(1, int(len(tasks_to_load) * buffer_load_fraction))
        # Sample from tasks_to_load, which now only contains valid tasks
        final_tasks_to_process = random.sample(tasks_to_load, num_tasks_to_sample)
        print(f"Sampling {num_tasks_to_sample} tasks (with metadata & in map) from buffer based on fraction {buffer_load_fraction}.")
    else:
        final_tasks_to_process = tasks_to_load # Use all valid tasks

    print(f"Processing buffer data for {len(final_tasks_to_process)} tasks: {final_tasks_to_process}")
    skipped_buffer_tasks = [] # Keep track of tasks skipped during processing

    # --- Loop only over tasks confirmed to have metadata and be in the task map ---
    for buf_task_id in final_tasks_to_process:
        df_buf = buffer_data_loaded[buf_task_id]
        # Access metadata (guaranteed to exist)
        buf_meta = metadata[buf_task_id]
        buf_target_col = buf_meta.get('target_variable_name')
        buf_feature_names = buf_meta.get('feature_names')
        buf_preprocessor_path = buf_meta.get('preprocessor_path')
        buf_target_scaler_path = buf_meta.get('target_scaler_path')
        buf_task_type = buf_meta.get('task_type')
        buf_label_map = buf_meta.get('label_map') # Needed for classification

        # --- Validate buffer task metadata fields ---
        if not all([buf_target_col, buf_feature_names, buf_preprocessor_path, buf_task_type]):
            print(f"  Warning: Incomplete metadata fields for buffer task '{buf_task_id}'. Skipping.")
            skipped_buffer_tasks.append(buf_task_id); continue
        if buf_task_type == 'classification' and buf_label_map is None:
             print(f"  Warning: Label map missing in metadata for classification buffer task '{buf_task_id}'. Skipping.")
             skipped_buffer_tasks.append(buf_task_id); continue
        if not os.path.exists(buf_preprocessor_path):
             print(f"  Warning: Preprocessor file not found for buffer task '{buf_task_id}' at '{buf_preprocessor_path}'. Skipping.")
             skipped_buffer_tasks.append(buf_task_id); continue

        # --- Load buffer preprocessor and scaler ---
        try: buf_preprocessor = joblib.load(buf_preprocessor_path)
        except Exception as e: print(f"  Warning: Failed to load preprocessor for '{buf_task_id}': {e}. Skipping."); skipped_buffer_tasks.append(buf_task_id); continue

        buf_y_scaler = None
        if buf_task_type == 'regression' and buf_target_scaler_path and os.path.exists(buf_target_scaler_path):
            try: buf_y_scaler = joblib.load(buf_target_scaler_path)
            except Exception as e: print(f"  Warning: Failed to load target scaler for '{buf_task_id}': {e}. Using unscaled targets.")

        # --- Preprocess buffer data ---
        try:
             # Ensure buffer dataframe has the necessary columns
             if not set(buf_feature_names).issubset(df_buf.columns):
                  missing_feats = set(buf_feature_names) - set(df_buf.columns)
                  print(f"  Warning: Missing feature columns {missing_feats} in buffer data for task '{buf_task_id}'. Skipping.")
                  skipped_buffer_tasks.append(buf_task_id); continue
             if buf_target_col not in df_buf.columns:
                  print(f"  Warning: Target column '{buf_target_col}' missing in buffer data for task '{buf_task_id}'. Skipping.")
                  skipped_buffer_tasks.append(buf_task_id); continue

             # Select features and transform
             X_buf = df_buf[buf_feature_names]
             X_buf_p = buf_preprocessor.transform(X_buf)
             X_buf_t = torch.tensor(X_buf_p, dtype=torch.float32)

             # Prepare target tensor
             y_buf_series = df_buf[buf_target_col]
             if buf_task_type == 'classification':
                 # Map labels to indices using the loaded label map
                 buf_test_label_map = {str(L): i for i, L in buf_label_map.items()} if buf_label_map else {}
                 y_buf_numeric = y_buf_series.astype(str).map(buf_test_label_map).fillna(-1).astype(int)
                 y_buf_t = torch.tensor(y_buf_numeric, dtype=torch.long) # Shape (N_buf,)
             else: # Regression
                 y_buf_numeric = pd.to_numeric(y_buf_series, errors='coerce')
                 if y_buf_numeric.isnull().any():
                      print(f"  Warning: NaNs found in buffer target column for '{buf_task_id}' after numeric conversion. Skipping task.")
                      skipped_buffer_tasks.append(buf_task_id); continue

                 if buf_y_scaler: # Scale if scaler loaded successfully
                     y_buf_scaled = buf_y_scaler.transform(y_buf_numeric.values.reshape(-1, 1))
                     y_buf_t = torch.tensor(y_buf_scaled, dtype=torch.float32) # Keep shape (N_buf, 1)
                 else: # Use unscaled targets if scaler failed or wasn't needed
                     y_buf_t = torch.tensor(y_buf_numeric.values, dtype=torch.float32).unsqueeze(1) # Ensure shape (N_buf, 1)

             buffer_tensors[buf_task_id] = (X_buf_t, y_buf_t)

        except Exception as e:
             print(f"  Error processing buffer data for task '{buf_task_id}': {e}. Skipping.")
             skipped_buffer_tasks.append(buf_task_id)

    if skipped_buffer_tasks: print(f"Skipped processing buffer data for tasks: {list(set(skipped_buffer_tasks))}")
    print(f"Finished processing buffer. Using data from {len(buffer_tensors)} tasks.")


    # --- 9. Create Combined DataLoader with Custom Collate ---
    current_task_tensors = (X_train_t, y_train_tensor) # y_train_tensor is (N, 1) or (N,)
    combined_dataset = MixedRehearsalDataset(current_task_tensors, current_task_index, buffer_tensors, _TRAINING_TASK_MAP)

    if len(combined_dataset) == 0:
         print("Error: Combined dataset is empty. Cannot train. Check current task data and buffer processing.")
         return

    # Use the custom collate function with padding
    combined_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True,
                                 drop_last=True, # drop_last helps avoid issues with very small final batches
                                 collate_fn=custom_collate_fn_padding, # Use padding collate function
                                 num_workers=0) # Set num_workers=0 for easier debugging if issues arise

    print(f"Created combined DataLoader with {len(combined_dataset)} total samples using padding collation.")


    # --- 10. Optimizer Definition (Handled in step 6) ---
    # The optimizer was already initialized or updated in step 6.


    # --- 11. Training Loop w/ Rehearsal & Early Stopping ---
    print(f"\nStarting training loop for {epochs} epochs...")
    best_val_loss = float('inf'); epochs_no_improve = 0; best_model_state = None
    training_start_time = time.time() # Use time.time()

    # Check if validation data exists for early stopping / logging
    has_validation_data = X_val_t is not None and len(X_val_t) > 0

    for epoch in range(epochs):
        epoch_start_time = time.time()
        model.train() # Set model to training mode
        epoch_loss = 0.0; batches_processed_epoch = 0

        for i, (batch_X, batch_y, batch_task_indices) in enumerate(combined_loader):
            # batch_X shape: (batch_size, max_len), batch_y shape: (batch_size, 1) or (batch_size,)
            # batch_task_indices shape: (batch_size,)

            # Move batch data to the correct device
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            batch_task_indices = batch_task_indices.to(device)

            optimizer.zero_grad()
            batch_total_loss = 0.0; samples_in_loss = 0

            # --- Model Forward Pass ---
            try:
                # Pass the integer-keyed reverse map
                out = model(batch_X, batch_task_indices, _TRAINING_TASK_MAP_REVERSE) # Output shape depends on head

                # --- Loss Calculation (Per-Task within Batch) ---
                unique_indices_in_batch = torch.unique(batch_task_indices)

                for task_idx_tensor in unique_indices_in_batch:
                    task_idx = task_idx_tensor.item() # Get Python int index
                    mask = (batch_task_indices == task_idx_tensor) # Create mask using tensor index

                    # Select subset of outputs and targets for this task
                    y_sub_batch = batch_y[mask]
                    out_sub_batch = out[mask]

                    # Determine task properties (type, criterion)
                    task_id_str = _TRAINING_TASK_MAP_REVERSE.get(task_idx)
                    # This check should not fail due to pre-filtering in step 8
                    if task_id_str is None: continue

                    is_current_task = (task_id_str == task_id)
                    # Metadata lookup should succeed due to pre-filtering
                    task_meta = metadata.get(task_id_str)
                    if task_meta is None: continue # Should not happen

                    sub_task_type = task_meta.get('task_type', 'regression')

                    # Select appropriate loss criterion
                    if is_current_task:
                        sub_criterion = criterion # Use the criterion defined for the current task
                    else: # Rehearsal task
                         sub_criterion = nn.CrossEntropyLoss(ignore_index=-1) if sub_task_type == 'classification' else nn.MSELoss()

                    # --- Ensure correct shapes for loss ---
                    if isinstance(sub_criterion, nn.MSELoss):
                        # MSELoss expects (N, *) and (N, *). Ensure targets are float.
                        if y_sub_batch.dtype != torch.float32: y_sub_batch = y_sub_batch.float()
                        # Target shape is likely (N_sub, 1), Output shape is (N_sub, 1)
                        # Ensure they match exactly
                        if out_sub_batch.shape != y_sub_batch.shape:
                             print(f"W: MSELoss shape mismatch for task {task_id_str}. Out: {out_sub_batch.shape}, Target: {y_sub_batch.shape}")
                             continue # Skip this sub-batch if shapes don't match
                    elif isinstance(sub_criterion, nn.CrossEntropyLoss):
                         # CrossEntropyLoss expects (N, C) and (N). Ensure target is Long.
                         if y_sub_batch.dtype != torch.long: y_sub_batch = y_sub_batch.long()
                         # Target should be 1D (N,) - squeeze the fetched y_sub_batch which is (N_sub, 1)
                         if y_sub_batch.ndim > 1: y_sub_batch = y_sub_batch.squeeze(-1)
                         # Output should be (N, C)
                         if out_sub_batch.ndim != 2:
                              print(f"W: CrossEntropy output dim mismatch for task {task_id_str}. Out: {out_sub_batch.shape}")
                              continue # Skip

                    # --- Calculate and accumulate loss ---
                    if out_sub_batch.shape[0] > 0: # Ensure sub-batch is not empty
                        try:
                            loss = sub_criterion(out_sub_batch, y_sub_batch)
                            batch_total_loss += loss * len(y_sub_batch) # Weight loss by sub-batch size
                            samples_in_loss += len(y_sub_batch)
                        except Exception as loss_err:
                             print(f"ERROR during loss calculation for task {task_id_str} (Index {task_idx}): {loss_err}")
                             print(f"  Output shape: {out_sub_batch.shape}, dtype: {out_sub_batch.dtype}")
                             print(f"  Target shape: {y_sub_batch.shape}, dtype: {y_sub_batch.dtype}")
                             continue
                    # No need for shape mismatch check here if handled above

                # --- Backpropagation for the whole batch ---
                if isinstance(batch_total_loss, torch.Tensor) and samples_in_loss > 0:
                    avg_batch_loss = batch_total_loss / samples_in_loss # Average loss over samples processed
                    if avg_batch_loss.requires_grad:
                        avg_batch_loss.backward()
                        optimizer.step()
                        epoch_loss += avg_batch_loss.item() # Accumulate loss for epoch average
                        batches_processed_epoch += 1
                    else: # Record loss even if no grad
                         epoch_loss += avg_batch_loss.item()
                         batches_processed_epoch += 1
                elif samples_in_loss == 0 and len(unique_indices_in_batch) > 0: # Avoid warning if batch was truly empty
                    print(f"Warning: No samples contributed to loss in batch {i}. Skipping backprop.")
                # --- End Batch Processing ---

            except (ValueError, RuntimeError, KeyError, IndexError) as model_err:
                 print(f"\n!!! ERROR during model forward/loss for batch {i}: {model_err} !!!")
                 print(f"  Batch X shape: {batch_X.shape}")
                 print(f"  Batch Y shape: {batch_y.shape}")
                 print(f"  Batch Task Indices: {batch_task_indices}")
                 print("  Skipping this batch.")
                 continue
            # --- End Batch try-except ---
        # --- End Epoch Loop (Batches) ---

        avg_train_loss = epoch_loss / batches_processed_epoch if batches_processed_epoch > 0 else 0
        epoch_duration_sec = time.time() - epoch_start_time

        # --- Validation Step ---
        current_val_loss = float('inf')
        if has_validation_data:
            model.eval() # Set model to evaluation mode
            val_loss_accum = 0.0
            val_samples = 0
            with torch.no_grad():
                 X_val_dev = X_val_t.to(device) # Shape (N_val, features)
                 y_val_dev = y_val_tensor.to(device) # Shape (N_val, 1) or (N_val,)
                 val_task_indices = torch.full((len(X_val_dev),), current_task_index, dtype=torch.long, device=device)

                 try:
                      # --- Pad Validation Data ---
                      max_feature_size_global = 0
                      for m_task_id, m_meta in metadata.items():
                           max_feature_size_global = max(max_feature_size_global, m_meta.get('processed_input_size', 0))
                      if current_processed_input_size > max_feature_size_global:
                           max_feature_size_global = current_processed_input_size # Current task might be largest

                      if max_feature_size_global > X_val_dev.shape[1]:
                          pad_len_val = max_feature_size_global - X_val_dev.shape[1]
                          X_val_padded = F.pad(X_val_dev, (0, pad_len_val), "constant", 0)
                      else:
                          X_val_padded = X_val_dev # No padding needed

                      # --- Process Validation in Mini-Batches (to avoid OOM) ---
                      val_batch_size = batch_size * 2 # Often can use larger batch for inference
                      num_val_batches = (len(X_val_padded) + val_batch_size - 1) // val_batch_size

                      for vb in range(num_val_batches):
                          start_idx = vb * val_batch_size
                          end_idx = min((vb + 1) * val_batch_size, len(X_val_padded))

                          val_batch_x = X_val_padded[start_idx:end_idx]
                          val_batch_y = y_val_dev[start_idx:end_idx]
                          val_batch_indices = val_task_indices[start_idx:end_idx]

                          val_outputs = model(val_batch_x, val_batch_indices, _TRAINING_TASK_MAP_REVERSE)

                          # Ensure shapes match for validation loss
                          if isinstance(loss_criterion_val, nn.MSELoss):
                              if val_outputs.shape != val_batch_y.shape: # Both should be (N_sub, 1)
                                  print(f"W: Val MSELoss shape mismatch. Out: {val_outputs.shape}, Target: {val_batch_y.shape}")
                                  # Attempt fix if output is (N,1) and target is (N,)? No, should match now.
                                  continue # Skip batch if mismatch
                          elif isinstance(loss_criterion_val, nn.CrossEntropyLoss):
                               if val_batch_y.ndim > 1: val_batch_y = val_batch_y.squeeze(-1) # Target should be (N,)

                          val_loss = loss_criterion_val(val_outputs, val_batch_y)
                          val_loss_accum += val_loss.item() * len(val_batch_y) # Accumulate total loss
                          val_samples += len(val_batch_y)

                      if val_samples > 0:
                           current_val_loss = val_loss_accum / val_samples # Calculate average loss
                      else:
                           current_val_loss = float('inf') # Assign infinity if no samples processed

                 except Exception as eval_err:
                      print(f"\nError during validation forward pass (Epoch {epoch+1}): {eval_err}")
                      current_val_loss = float('inf') # Penalize validation error

        # --- Log Epoch Summary (Less Frequently) ---
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch [{epoch+1}/{epochs}], Avg Train Loss: {avg_train_loss:.6f}", end="")
            if has_validation_data: print(f", Val Loss (Cur Task): {current_val_loss:.6f}", end="")
            print(f", Time: {epoch_duration_sec:.2f}s") # Use seconds

            # --- Early Stopping Check (only if validation data exists) ---
            # Moved inside the logging block to avoid printing improvement message every epoch
            if has_validation_data:
                if current_val_loss < best_val_loss:
                    best_val_loss = current_val_loss
                    epochs_no_improve = 0
                    best_model_state = copy.deepcopy(model.state_dict()) # Save best model state
                    print(f"  --> New best validation loss: {best_val_loss:.6f}. Saving model state.")
                else:
                    epochs_no_improve += 1
                    # print(f"  Validation loss did not improve ({epochs_no_improve}/{early_stopping_patience}).") # Optional verbose
                if epochs_no_improve >= early_stopping_patience:
                    print(f"\nEarly stopping triggered at epoch {epoch+1} after {early_stopping_patience} epochs without improvement.")
                    break # Exit training loop
    # --- End Epoch Loop ---

    training_duration_sec = time.time() - training_start_time
    print(f"Training finished. Total time: {training_duration_sec:.2f}s")


    # --- 12. Load Best Model & Evaluate on Test Set ---
    if best_model_state:
        print("Loading best model state based on validation performance...")
        model.load_state_dict(best_model_state)
    else:
        print("Warning: No best model state saved (no validation improvement or no validation set). Evaluating final model state.")

    model.eval() # Set model to evaluation mode for test set
    print(f"\n--- Evaluation on Test Set (Task: {task_id}) ---")
    # Ensure test data is on the correct device
    X_test_dev = X_test_t.to(device)
    # Note: y_test_tensor is kept on CPU in original scale for metrics calculation

    # --- Pad test data ---
    max_feature_size_global = 0
    for m_task_id, m_meta in metadata.items():
         max_feature_size_global = max(max_feature_size_global, m_meta.get('processed_input_size', 0))
    if current_processed_input_size > max_feature_size_global:
         max_feature_size_global = current_processed_input_size

    if max_feature_size_global > X_test_dev.shape[1]:
         pad_len_test = max_feature_size_global - X_test_dev.shape[1]
         X_test_padded = F.pad(X_test_dev, (0, pad_len_test), "constant", 0)
    else:
         X_test_padded = X_test_dev

    # Create task indices for the test set
    test_task_indices = torch.full((len(X_test_padded),), current_task_index, dtype=torch.long, device=device)

    # --- Predict on Test Set (in Mini-Batches) ---
    test_outputs_list = []
    test_batch_size = batch_size * 2
    num_test_batches = (len(X_test_padded) + test_batch_size - 1) // test_batch_size

    with torch.no_grad():
        try:
            for tb in range(num_test_batches):
                start_idx = tb * test_batch_size
                end_idx = min((tb + 1) * test_batch_size, len(X_test_padded))

                test_batch_x = X_test_padded[start_idx:end_idx]
                test_batch_indices = test_task_indices[start_idx:end_idx]

                test_batch_outputs_raw = model(test_batch_x, test_batch_indices, _TRAINING_TASK_MAP_REVERSE)
                test_outputs_list.append(test_batch_outputs_raw.cpu()) # Move outputs to CPU

            # Concatenate results from all batches
            if not test_outputs_list:
                 raise ValueError("No outputs generated during test prediction.")
            test_outputs_raw = torch.cat(test_outputs_list, dim=0)

        except Exception as test_err:
            print(f"Error during test set prediction: {test_err}")
            return # Cannot evaluate if prediction fails

    # --- Calculate Metrics ---
    if task_type == 'classification':
        targets_orig = y_test_tensor.numpy() # Shape (N,) indices or -1
        preds_idx = torch.argmax(test_outputs_raw, dim=1).numpy() # Shape (N,) indices

        valid_idx = [i for i, t in enumerate(targets_orig) if t != -1]
        if not valid_idx:
            print("  Warning: No valid test samples found after filtering unknown labels (-1). Cannot calculate metrics.")
        else:
            if len(valid_idx) < len(targets_orig):
                 print(f"  Info: Evaluating on {len(valid_idx)} / {len(targets_orig)} test samples (excluding unknown labels).")

            valid_targets = targets_orig[valid_idx]
            valid_preds = preds_idx[valid_idx]

            try:
                 acc = accuracy_score(valid_targets, valid_preds)
                 f1 = f1_score(valid_targets, valid_preds, average='weighted', zero_division=0)
                 print(f"  Test Accuracy: {acc*100:.2f}%")
                 print(f"  Test Weighted F1-Score: {f1:.4f}")
            except Exception as metric_err: print(f"  Error calculating classification metrics: {metric_err}")

    else: # Regression
        targets_orig = y_test_tensor.numpy() # Shape (N,), original scale
        preds_scaled = test_outputs_raw.numpy().flatten() # Shape (N,), scaled predictions

        if len(targets_orig) != len(preds_scaled):
             print(f"  Error: Test target ({len(targets_orig)}) and prediction ({len(preds_scaled)}) length mismatch. Cannot calculate metrics.")
        elif len(targets_orig) == 0:
             print("  Error: Test set has zero samples. Cannot calculate metrics.")
        else:
             try:
                 if y_scaler: # Inverse transform predictions if scaler exists
                     preds_orig = y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
                 else:
                     print("  Warning: No target scaler found. Reporting metrics on potentially scaled predictions.")
                     preds_orig = preds_scaled

                 r2 = r2_score(targets_orig, preds_orig)
                 mae = mean_absolute_error(targets_orig, preds_orig)
                 rmse = mean_squared_error(targets_orig, preds_orig, squared=False) # RMSE

                 print(f"  Test Explained Variance (R²): {r2:.4f}")
                 print(f"  Test Mean Absolute Error (MAE): {mae:.4f}")
                 print(f"  Test Root Mean Squared Error (RMSE): {rmse:.4f}")

             except Exception as e: print(f"  Error calculating regression metrics: {e}")


    # --- 13. Update Rehearsal Buffer ---
    if rehearsal_samples > 0:
        num_to_add = min(rehearsal_samples, len(df_train))
        if num_to_add > 0:
            print(f"Selecting {num_to_add} samples from training data for rehearsal buffer...")
            # Ensure the sample is serializable (e.g., no complex objects if added)
            df_buffer_sample = df_train.sample(n=num_to_add, random_state=42)
            save_rehearsal_data(df_buffer_sample, task_id)
        else:
             print("Not enough training samples to add to rehearsal buffer.")
    else:
         print("Rehearsal samples set to 0. Buffer not updated.")

    # --- 14. Save Final State ---
    if best_model_state:
        print("Saving best model state found during training.")
        model.load_state_dict(best_model_state)
    else:
        print("Saving final model state (no validation improvement or no validation set).")

    # Update metadata for the current task
    task_metadata_to_save = {
        'dataset_filepath': str(dataset_filepath), # Ensure path is string
        'target_variable_name': str(target_variable_name),
        'feature_names': feature_names, # List of original feature names
        'processed_input_size': int(current_processed_input_size), # Size after preprocessing
        'task_type': str(task_type), # 'regression' or 'classification'
        'output_size': int(output_size), # 1 for regression, num_classes for classification
        'label_map': label_map, # Only for classification (dict: index -> label string)
        'preprocessor_path': str(preprocessor_path), # Path to saved preprocessor .joblib
        'target_scaler_path': str(y_scaler_path) if y_scaler_path else None # Path or None
    }
    # Ensure metadata is JSON serializable before adding
    try:
        json.dumps(task_metadata_to_save) # Test serialization
        metadata[task_id] = task_metadata_to_save
    except TypeError as e:
        print(f"Error: Metadata for task {task_id} is not JSON serializable: {e}")
        print("  Skipping metadata update for this task.")

    # Save model, optimizer, metadata, and task map
    save_state(model, optimizer, metadata, _TRAINING_TASK_MAP) # Pass the potentially updated task map


# --- Example Usage ---
if __name__ == "__main__":
    # Define Hyperparameters
    BASE_LR = 1e-4
    BACKBONE_LR_SCALE = 0.05
    TASK_EMB_LR_SCALE = 0.2
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    PATIENCE = 10
    REHEARSAL_SAMPLES = 100 # Number of samples per task to store in buffer
    BUFFER_FRACTION = 0.5   # Fraction of *tasks* from buffer to use per training run
    BATCH_SIZE = 64         # Adjusted batch size

    # Define tasks to train sequentially
    tasks_to_train = [
        #{"id": "CarPrices_Ctx", "path": "/content/CarPricesPrediction.csv", "target": "Price"},
        #{"id": "HousePrice_Ctx", "path": "/content/House_Price.csv", "target": "SalePrice"},
        #{"id": "Stud_Marks_Ctx", "path": "/content/Synthetic_Student_Marks.csv", "target": "Marks"},
        #{"id": "LaptopPrice_Ctx", "path": "/content/laptop_price.csv", "target": "price"}, # Verify target name
        #{"id": "Smartphone_Ctx", "path": r"C:\Users\LENOVO\3D Objects\python\projects\Generalization_AI\Datasets\smartphones.csv", "target": "Final Price"}, # Verify target name
    ]

    # Clean up state dir before starting? (Optional, careful!)
    # import shutil
    # if os.path.exists(STATE_DIR):
    #     print(f"Deleting existing state directory: {STATE_DIR}")
    #     shutil.rmtree(STATE_DIR)

    # Train tasks one by one
    for task_info in tasks_to_train:
        print(f"\n{'='*25} Training Task: {task_info['id']} {'='*25}")
        DATASET_FILEPATH = task_info["path"]
        TARGET_COLUMN_NAME = task_info["target"]
        TASK_NAME_ID = task_info["id"]

        if os.path.exists(DATASET_FILEPATH):
             # Correctly pass target column name
             train_task(DATASET_FILEPATH, TARGET_COLUMN_NAME, TASK_NAME_ID,
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                        base_learning_rate=BASE_LR,
                        backbone_lr_scale=BACKBONE_LR_SCALE,
                        task_emb_lr_scale=TASK_EMB_LR_SCALE,
                        weight_decay=WEIGHT_DECAY,
                        early_stopping_patience=PATIENCE,
                        rehearsal_samples=REHEARSAL_SAMPLES,
                        buffer_load_fraction=BUFFER_FRACTION)
        else:
            print(f"ERROR: Dataset file not found for task '{TASK_NAME_ID}'. Skipping.")
            print(f"  Expected path: '{DATASET_FILEPATH}'")

    print("\n" + "="*30)
    print("Completed Contextual Training Example.")
    print("="*30)
