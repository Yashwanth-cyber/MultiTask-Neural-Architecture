# inference.py (Compatible with Contextual Training Script - V3 Indent Fix)
import pandas as pd
import torch
import torch.nn as nn
# import torch.nn.functional as F # Not strictly needed here
import torch.optim as optim # Needed to load optimizer state
# from sklearn.preprocessing import StandardScaler, OneHotEncoder # For type hints if needed
# from sklearn.compose import ColumnTransformer # For type hints if needed
import joblib
import os
import json
import numpy as np
import copy # Used in loading function

# --- Configuration & Paths --- (Should match training.py)
STATE_DIR = "ai_state_contextual" # Directory saved by training.py
MODEL_STATE_FILENAME = "contextual_model_state.pt"
METADATA_FILENAME = "contextual_metadata.json"
PREPROCESSOR_SUBDIR = "preprocessors"
TARGET_SCALER_SUFFIX = "_target_scaler.joblib"
TASK_MAP_FILENAME = "task_id_map.json" # Task ID to Index map

os.makedirs(STATE_DIR, exist_ok=True) # Ensure base dir exists
PREPROCESSOR_DIR_ABS = os.path.join(STATE_DIR, PREPROCESSOR_SUBDIR)
# We don't create PREPROCESSOR_DIR_ABS here, assume training created it
MODEL_STATE_PATH = os.path.join(STATE_DIR, MODEL_STATE_FILENAME)
METADATA_PATH = os.path.join(STATE_DIR, METADATA_FILENAME)
TASK_MAP_PATH = os.path.join(STATE_DIR, TASK_MAP_FILENAME)

# --- Constants (Should match training.py, but loaded from state if possible) ---
DATA_EMBEDDING_SIZE = 128
TASK_EMBEDDING_SIZE = 32
SHARED_HIDDEN_SIZES = [128, 64]
DROPOUT_RATE = 0.0 # Set dropout to 0 for inference

# --- Model Definition (Must match training.py) ---
class ContextualMultiTaskNN(nn.Module):
    def __init__(self, num_tasks, data_embedding_size, task_embedding_size, shared_hidden_sizes, dropout_rate):
        super().__init__()
        self.num_tasks = num_tasks
        self.data_embedding_size = data_embedding_size
        self.task_embedding_size = task_embedding_size
        self.task_embeddings = nn.Embedding(max(1, num_tasks), task_embedding_size)
        self.input_projectors = nn.ModuleDict()
        backbone_input_size = data_embedding_size + task_embedding_size
        self.shared_backbone = nn.Sequential()
        in_dim = backbone_input_size
        effective_shared_hidden_sizes = shared_hidden_sizes if shared_hidden_sizes else []
        for i, out_dim in enumerate(effective_shared_hidden_sizes):
            self.shared_backbone.add_module(f"shared_linear_{i}", nn.Linear(in_dim, out_dim))
            self.shared_backbone.add_module(f"shared_relu_{i}", nn.ReLU())
            self.shared_backbone.add_module(f"shared_dropout_{i}", nn.Dropout(dropout_rate))
            in_dim = out_dim
        self.shared_output_size = in_dim
        self.output_heads = nn.ModuleDict()

    # Use the forward pass from training.py which handles sample-by-sample processing
    def forward(self, x_batch, task_indices_batch, task_map_reverse):
        batch_size = x_batch.shape[0]
        outputs = []
        if not isinstance(task_indices_batch, torch.Tensor): task_indices_batch = torch.tensor(task_indices_batch, dtype=torch.long, device=x_batch.device)
        elif task_indices_batch.dtype != torch.long: task_indices_batch = task_indices_batch.long()
        if x_batch.dtype != torch.float32: x_batch = x_batch.to(torch.float32)

        for i in range(batch_size):
            x_sample_padded = x_batch[i].unsqueeze(0) # Input might not be padded for single inference
            task_index = task_indices_batch[i].item()
            task_index_tensor = torch.tensor([task_index], dtype=torch.long, device=x_batch.device)
            task_index_tensor = torch.clamp(task_index_tensor, min=0, max=self.task_embeddings.num_embeddings - 1)
            t_embed = self.task_embeddings(task_index_tensor)
            task_id_str = task_map_reverse.get(task_index)
            if task_id_str is None or task_id_str not in self.input_projectors: raise ValueError(f"Projector missing for task index {task_index} ('{task_id_str}')")
            if task_id_str not in self.output_heads: raise ValueError(f"Output head missing for task index {task_index} ('{task_id_str}')")
            current_projector = self.input_projectors[task_id_str]
            current_head = self.output_heads[task_id_str]
            original_feature_size = current_projector.in_features
            # For single inference, slicing might not be needed if input is already correct size
            x_sample_original = x_sample_padded[:, :original_feature_size]
            if x_sample_original.shape[1] != original_feature_size: raise RuntimeError(f"Data vs projector size mismatch task {task_id_str} ({x_sample_original.shape[1]} vs {original_feature_size})")
            d_embed = torch.relu(current_projector(x_sample_original))
            combined_embed = torch.cat([d_embed, t_embed], dim=1)
            shared_out = self.shared_backbone(combined_embed)
            prediction = current_head(shared_out)
            outputs.append(prediction)
        if not outputs: return torch.empty((0, 1), device=x_batch.device) # Handle empty batch case
        final_output = torch.cat(outputs, dim=0)
        return final_output

# --- Loading State (Adapted from training.py's load function) ---
def load_task_map(): # Renamed slightly for clarity
    if os.path.exists(TASK_MAP_PATH):
        try:
            with open(TASK_MAP_PATH, 'r') as f: task_map = json.load(f)
            # Ensure reverse map keys are INTEGERS
            task_map_reverse = {int(v): k for k, v in task_map.items()}
            print(f"Loaded task map with {len(task_map)} tasks.")
            return task_map, task_map_reverse
        except Exception as e: print(f"Warning: Failed to load task map '{TASK_MAP_PATH}': {e}"); return {}, {}
    print(f"Warning: Task map file not found: '{TASK_MAP_PATH}'"); return {}, {}

def load_metadata(): # Renamed slightly
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f: meta = json.load(f)
            print(f"Loaded metadata for {len(meta)} tasks.")
            return meta
        except Exception as e: print(f"Warning: Failed to load metadata '{METADATA_PATH}': {e}"); return {}
    print(f"Warning: Metadata file not found: '{METADATA_PATH}'"); return {}

def load_contextual_model(metadata=None, task_map=None):
    """Loads the ContextualMultiTaskNN model and its state."""
    model = None;
    data_emb_size = DATA_EMBEDDING_SIZE; task_emb_size = TASK_EMBEDDING_SIZE
    shared_hidden = SHARED_HIDDEN_SIZES; num_tasks_in_checkpoint = 0
    checkpoint = None

    if metadata is None: metadata = load_metadata()
    if task_map is None: task_map, _ = load_task_map() # Only need forward map here

    if os.path.exists(MODEL_STATE_PATH):
        try:
            checkpoint = torch.load(MODEL_STATE_PATH, map_location=torch.device('cpu'))
            data_emb_size = checkpoint.get('data_embedding_size', data_emb_size)
            task_emb_size = checkpoint.get('task_embedding_size', task_emb_size)
            num_tasks_in_checkpoint = checkpoint.get('num_tasks_trained', 0)
            print(f"Model state checkpoint found (trained for {num_tasks_in_checkpoint} tasks).")
        except Exception as e: print(f"Warning: Model state load failed ({e})."); checkpoint = None
    else: print(f"Error: Model state file not found at '{MODEL_STATE_PATH}'"); return None

    num_tasks_in_map = len(task_map)
    effective_num_tasks = max(num_tasks_in_checkpoint, num_tasks_in_map, 1)

    model = ContextualMultiTaskNN(effective_num_tasks, data_emb_size, task_emb_size, shared_hidden, dropout_rate=DROPOUT_RATE)
    print(f"Initialized model structure: MaxTasks={effective_num_tasks}.")

    # Define layer structures based on metadata before loading weights
    for task_id, task_info in metadata.items():
        proc_size = task_info.get('processed_input_size')
        out_size = task_info.get('output_size')
        if proc_size and task_id not in model.input_projectors: model.input_projectors[task_id] = nn.Linear(proc_size, data_emb_size)
        if out_size and task_id not in model.output_heads: model.output_heads[task_id] = nn.Linear(model.shared_output_size, out_size)

    if checkpoint:
        print("Loading weights from checkpoint...")
        try: # Load Embeddings
            if 'task_embeddings_state_dict' in checkpoint: model.task_embeddings.load_state_dict(checkpoint['task_embeddings_state_dict'], strict=False); print("  Loaded task embeddings.")
            else: print("  Warning: 'task_embeddings_state_dict' not found.")
            # Load Projectors
            if 'input_projectors_state_dict' in checkpoint: missing, _ = model.input_projectors.load_state_dict(checkpoint['input_projectors_state_dict'], strict=False); print(f"  Loaded input projectors (Missing: {missing}).")
            else: print("  Warning: 'input_projectors_state_dict' not found.")
            # Load Backbone
            if 'shared_backbone_state_dict' in checkpoint: model.shared_backbone.load_state_dict(checkpoint['shared_backbone_state_dict'], strict=True); print("  Loaded shared backbone.")
            else: print("  Warning: 'shared_backbone_state_dict' not found.")
            # Load Heads
            if 'output_heads_state_dict' in checkpoint: missing, _ = model.output_heads.load_state_dict(checkpoint['output_heads_state_dict'], strict=False); print(f"  Loaded output heads (Missing: {missing}).")
            else: print("  Warning: 'output_heads_state_dict' not found.")
            # Load shared size
            model.shared_output_size = checkpoint.get('shared_output_size', model.shared_output_size)
            print(f"  Using shared_output_size: {model.shared_output_size}")
        except Exception as e: print(f"Warning: Error loading state dict parts ({e}). Model might be partially loaded.")
    else: return None # Should not happen if check above passed, but defensive

    return model

# --- Task Identification Utility --- (Identifies task based on exact feature name match)
def identify_task(sample_features_list, metadata):
    """Identifies the task ID by matching the feature names exactly."""
    sample_features_set = set(sample_features_list)
    if not sample_features_set: # Handle empty input
        print("Warning: Input data dictionary has no keys (features).")
        return None
    for task_id, task_info in metadata.items():
        task_features = task_info.get('feature_names')
        # Ensure task_features is a list/tuple before creating set
        if isinstance(task_features, (list, tuple)) and set(task_features) == sample_features_set:
            return task_id
    print(f"Warning: No task found with exact feature match for features: {sample_features_set}")
    return None

# --- Inference Function ---
def predict_sample_contextual(data_sample_dict):
    """
    Performs inference using the ContextualMultiTaskNN model,
    identifying the task based on input features.
    """
    if not isinstance(data_sample_dict, dict):
        print("Error: Input must be a dictionary.")
        return None, None

    print(f"\n===== Inference (Contextual Arch) =====")
    print(f"Input sample keys: {list(data_sample_dict.keys())}")

    # --- Device Selection ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load State (Metadata, Task Map, Model) ---
    metadata = load_metadata()
    if not metadata: print("Error: Metadata not found."); return None, None
    task_map, task_map_reverse = load_task_map()
    if not task_map: print("Error: Task map not found."); return None, None

    model = load_contextual_model(metadata=metadata, task_map=task_map)
    if model is None: print("Error: Model load failed."); return None, None
    model.to(device)
    model.eval() # Set model to evaluation mode

    # --- 2. Identify Task ---
    input_features = list(data_sample_dict.keys())
    identified_task_id = identify_task(input_features, metadata)
    if identified_task_id is None:
        print("Error: Could not identify a matching task based on input features.")
        return None, None
    print(f"Identified Task: {identified_task_id}")
    task_info = metadata[identified_task_id]

    # --- 3. Load Preprocessors for Identified Task ---
    preprocessor_path = task_info.get('preprocessor_path')
    target_scaler = None
    preprocessor = None # Initialize

    if not preprocessor_path:
        print(f"Error: Preprocessor path missing in metadata for task '{identified_task_id}'.")
        return None, identified_task_id
    # Construct full path if relative
    full_preprocessor_path = preprocessor_path if os.path.isabs(preprocessor_path) else os.path.join(PREPROCESSOR_DIR_ABS, os.path.basename(preprocessor_path))
    if not os.path.exists(full_preprocessor_path):
        print(f"Error: Feature preprocessor file not found at '{full_preprocessor_path}' (derived from '{preprocessor_path}')")
        return None, identified_task_id

    try:
        preprocessor = joblib.load(full_preprocessor_path)
        print(f"Loaded preprocessor for task '{identified_task_id}'.")
    except Exception as e:
        print(f"Error loading feature preprocessor '{full_preprocessor_path}': {e}")
        return None, identified_task_id

    # Load target scaler if regression task
    if task_info.get('task_type') == 'regression':
        scaler_path = task_info.get('target_scaler_path')
        if scaler_path:
             full_scaler_path = scaler_path if os.path.isabs(scaler_path) else os.path.join(PREPROCESSOR_DIR_ABS, os.path.basename(scaler_path))
             if os.path.exists(full_scaler_path):
                 try: target_scaler = joblib.load(full_scaler_path); print("Loaded target scaler.")
                 except Exception as e: print(f"Warning: Could not load target scaler '{full_scaler_path}': {e}.")
             else: print(f"Warning: Target scaler file not found: '{full_scaler_path}'")
        else: print("Info: No target scaler path in metadata for this regression task.")

    # --- 4. Preprocess Sample ---
    sample_df = pd.DataFrame([data_sample_dict])
    try:
        task_feature_names = task_info.get('feature_names')
        if not task_feature_names: raise ValueError(f"Feature names missing for task '{identified_task_id}'.")
        if not set(task_feature_names).issubset(sample_df.columns):
             missing = set(task_feature_names) - set(sample_df.columns)
             raise ValueError(f"Input sample missing features for task '{identified_task_id}': {missing}")

        sample_df_ordered = sample_df[task_feature_names] # Select and order
        sample_processed = preprocessor.transform(sample_df_ordered)
        sample_tensor = torch.tensor(sample_processed, dtype=torch.float32).to(device)

        expected_proj_input = model.input_projectors[identified_task_id].in_features
        if sample_tensor.shape[1] != expected_proj_input: raise ValueError(f"Processed sample size ({sample_tensor.shape[1]}) != projector input ({expected_proj_input}) for task '{identified_task_id}'.")

    except ValueError as e: print(f"Error during preprocessing: {e}"); return None, identified_task_id
    except KeyError as e: print(f"Error: Feature mismatch during preprocessing: {e}"); return None, identified_task_id
    except Exception as e: print(f"Error preprocessing sample: {e}"); return None, identified_task_id

    # --- 5. Predict ---
    prediction_final = None
    try:
        task_index = task_map.get(identified_task_id)
        if task_index is None: raise ValueError(f"Task ID '{identified_task_id}' not found in task map.")
        task_index_tensor = torch.tensor([task_index], dtype=torch.long).to(device)

        with torch.no_grad():
            output_raw = model(sample_tensor, task_index_tensor, task_map_reverse)
            output_raw = output_raw.cpu()

    except Exception as e: print(f"Error during model prediction: {e}"); return None, identified_task_id

    # --- 6. Post-process ---
    try:
        task_type = task_info.get('task_type')
        if task_type == 'classification':
            pred_idx = torch.argmax(output_raw, dim=1).item()
            label_map = task_info.get('label_map')
            if label_map:
                 prediction_final = label_map.get(str(pred_idx)) # Try str key first
                 # --- Corrected Indentation ---
                 if prediction_final is None:
                     prediction_final = label_map.get(pred_idx, f"Index_{pred_idx}_NotFound") # Try integer key
                 # --- End Correction ---
            else:
                prediction_final = pred_idx # Return index if no map
            print(f"Predicted Label: {prediction_final} (Index: {pred_idx})")
        elif task_type == 'regression':
            prediction_scaled = output_raw.item()
            if target_scaler:
                try: prediction_final = target_scaler.inverse_transform([[prediction_scaled]])[0][0]; print(f"Predicted Value (Original Scale): {prediction_final:.4f}")
                except Exception as e: print(f"Error inverse transforming prediction: {e}"); prediction_final = prediction_scaled; print(f"Predicted Value (Scaled): {prediction_final:.4f}")
            else: prediction_final = prediction_scaled; print(f"Predicted Value (Scaled, no scaler): {prediction_final:.4f}")
        else:
            print(f"Warning: Unknown task type '{task_type}'. Returning raw output.")
            prediction_final = output_raw.numpy()

    except Exception as e: print(f"Error during post-processing: {e}")

    return prediction_final, identified_task_id

# --- Example Usage ---
if __name__ == "__main__":

    # --- Create a Generic Example Input ---
    # IMPORTANT: The keys (feature names) in this dictionary MUST EXACTLY MATCH
    # the 'feature_names' stored in the metadata for ONE of the tasks
    # trained by training.py. Otherwise, identify_task will fail.

    # Example: Replace with features matching one of YOUR trained tasks
    # Check your 'contextual_metadata.json' file!
    generic_input = {
        'Condition': 'Excellent',
        'Year': 2012,
        'Model': 'Civic',
        'Mileage': 99506,
        'Make': 'Honda'
    }


    # If 'TaskA_ID' does not exist in your metadata with exactly these
    # feature names, the inference will fail at the "Identify Task" step.

    print("\n--- Predicting for Generic Sample ---")
    # Make sure the model and metadata files exist before calling prediction
    if not os.path.exists(MODEL_STATE_PATH) or not os.path.exists(METADATA_PATH) or not os.path.exists(TASK_MAP_PATH):
         print("Error: Missing required state files (model, metadata, or task map). Cannot run inference.")
    else:
        predicted_value, identified_task = predict_sample_contextual(generic_input)

        if predicted_value is not None:
            print(f"\n=======================================")
            print(f"Input Data: {generic_input}")
            print(f"Identified Task: '{identified_task}'")
            print(f"Final Prediction: {predicted_value}")
            print(f"=======================================")
        else:
            print("\nInference failed. Reasons could include:")
            print("  - Input features didn't exactly match any trained task's features.")
            print("  - Missing model state, metadata, or task map files.")
            print("  - Missing preprocessor or scaler files for the identified task.")
            print("  - Errors during model loading, preprocessing, or prediction.")
