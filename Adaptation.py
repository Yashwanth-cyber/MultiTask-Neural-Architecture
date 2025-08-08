# adaptation.py (Contextual NN Arch - Two-Stage Adaptation: 1. Attention Layers, 2. Fine-tuning)
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F # For softmax, relu
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, f1_score
import joblib
import os
import json
import numpy as np
import copy # For best state saving
import time

# --- Configuration & Paths --- (Same)
STATE_DIR = "ai_state_contextual"
MODEL_STATE_FILENAME = "contextual_model_state.pt"
METADATA_FILENAME = "contextual_metadata.json"
PREPROCESSOR_SUBDIR = "preprocessors"
TARGET_SCALER_SUFFIX = "_target_scaler.joblib"
TASK_MAP_FILENAME = "task_id_map.json"
os.makedirs(STATE_DIR, exist_ok=True)
MODEL_STATE_PATH = os.path.join(STATE_DIR, MODEL_STATE_FILENAME)
METADATA_PATH = os.path.join(STATE_DIR, METADATA_FILENAME)
TASK_MAP_PATH = os.path.join(STATE_DIR, TASK_MAP_FILENAME)
PREPROCESSOR_DIR_ABS = os.path.join(STATE_DIR, PREPROCESSOR_SUBDIR)

# --- Constants --- (Same)
DATA_EMBEDDING_SIZE = 128
TASK_EMBEDDING_SIZE = 32
SHARED_HIDDEN_SIZES = [128, 64]
DROPOUT_RATE = 0.0 # Keep dropout off during adaptation/finetuning

# --- Model Definition (ContextualMultiTaskNN) --- (Same as before)
class ContextualMultiTaskNN(nn.Module):
    def __init__(self, num_tasks, data_embedding_size, task_embedding_size, shared_hidden_sizes, dropout_rate):
        super().__init__()
        self.num_tasks = num_tasks
        self.data_embedding_size = data_embedding_size
        self.task_embedding_size = task_embedding_size
        self.task_embeddings = nn.Embedding(max(1, num_tasks), task_embedding_size) # Ensure num_tasks >= 1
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

    def forward_for_adaptation(self, data_embedding, task_embedding_context, backbone_requires_grad=False):
        if data_embedding.shape[1] != self.data_embedding_size: raise ValueError(f"Data embedding size mismatch")
        if task_embedding_context.shape[1] != self.task_embedding_size: raise ValueError(f"Task context embedding size mismatch")
        if data_embedding.shape[0] != task_embedding_context.shape[0]:
             if task_embedding_context.shape[0] == 1: task_embedding_context = task_embedding_context.expand(data_embedding.shape[0], -1)
             else: raise ValueError("Batch sizes mismatch between data and task context")
        combined_embed = torch.cat([data_embedding, task_embedding_context], dim=1)
        if backbone_requires_grad:
             # Mode (train/eval) should be set outside
             shared_out = self.shared_backbone(combined_embed)
        else:
             # Mode (train/eval) should be set outside
             with torch.no_grad(): shared_out = self.shared_backbone(combined_embed)
        return shared_out

    def get_task_embedding_weights(self):
        return self.task_embeddings.weight.detach()

# --- Loading Utilities --- (Same as before)
def load_task_map():
    if os.path.exists(TASK_MAP_PATH):
        try:
            with open(TASK_MAP_PATH, 'r') as f: task_map = json.load(f)
            task_map_reverse = {int(v): k for k, v in task_map.items()}
            print(f"Loaded task map with {len(task_map)} tasks.")
            return task_map, task_map_reverse
        except Exception as e: print(f"Warning: Task map load failed ({e})."); return {}, {}
    print("Warning: Task map file not found.")
    return {}, {}

def load_metadata():
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f: return json.load(f)
        except Exception as e: print(f"Warning: Metadata load failed ({e})."); return {}
    print("Warning: Metadata file not found.")
    return {}

def load_base_model_for_adaptation(task_map=None):
    model = None; data_emb_size = DATA_EMBEDDING_SIZE; task_emb_size = TASK_EMBEDDING_SIZE
    shared_hidden = copy.deepcopy(SHARED_HIDDEN_SIZES); num_tasks_loaded = 0
    if task_map is None: task_map = {}
    checkpoint = None
    if os.path.exists(MODEL_STATE_PATH):
        try:
            checkpoint = torch.load(MODEL_STATE_PATH, map_location=torch.device('cpu'))
            data_emb_size = checkpoint.get('data_embedding_size', DATA_EMBEDDING_SIZE)
            task_emb_size = checkpoint.get('task_embedding_size', TASK_EMBEDDING_SIZE)
            num_tasks_loaded = checkpoint.get('num_tasks_trained', len(task_map))
            print(f"Model state checkpoint found (trained for {num_tasks_loaded} tasks).")
            print(f"  Checkpoint Hyperparams: DataEmb={data_emb_size}, TaskEmb={task_emb_size}")
        except Exception as e: print(f"Warning: Model state load failed ({e}).")
    else: print("No model state checkpoint found.")
    effective_num_tasks = max(num_tasks_loaded, len(task_map), 1)
    model = ContextualMultiTaskNN(effective_num_tasks, data_emb_size, task_emb_size, shared_hidden, dropout_rate=DROPOUT_RATE)
    print(f"Initialized model structure with DataEmb={data_emb_size}, TaskEmb={task_emb_size}, SharedHidden={shared_hidden}, NumTasks={effective_num_tasks}, Dropout={DROPOUT_RATE}.")
    if checkpoint: # Load Weights
        print("Loading weights from checkpoint...")
        try:
            # Load Embeddings
            if 'task_embeddings_state_dict' in checkpoint:
                saved_emb_state = checkpoint['task_embeddings_state_dict']
                if 'weight' in saved_emb_state:
                    saved_n_tasks_ckpt, saved_dim_ckpt = saved_emb_state['weight'].shape
                    current_embedding_slots = model.task_embeddings.num_embeddings
                    if saved_dim_ckpt != model.task_embedding_size: print(f"FATAL: Task embedding DIM mismatch! Ckpt={saved_dim_ckpt}, Model={model.task_embedding_size}."); return None
                    elif saved_n_tasks_ckpt != current_embedding_slots:
                        print(f"Resizing task embedding layer: Ckpt={saved_n_tasks_ckpt}, Model={current_embedding_slots}")
                        new_embedding = nn.Embedding(current_embedding_slots, model.task_embedding_size)
                        n_common = min(saved_n_tasks_ckpt, current_embedding_slots)
                        with torch.no_grad(): new_embedding.weight.data[:n_common] = saved_emb_state['weight'][:n_common]
                        model.task_embeddings = new_embedding; print(f"  Copied weights for {n_common} tasks.")
                    else: model.task_embeddings.load_state_dict(saved_emb_state); print("  Loaded task embeddings weights.")
                else: print("  ERROR: Invalid task embedding state dict in checkpoint.")
            else: print("  Warning: 'task_embeddings_state_dict' not found.")
            # Load Backbone
            if 'shared_backbone_state_dict' in checkpoint:
                try: model.shared_backbone.load_state_dict(checkpoint['shared_backbone_state_dict'], strict=True); print("  Loaded shared backbone weights (strict).")
                except RuntimeError: print(f"  Warning: Strict loading of backbone failed. Trying non-strict."); model.shared_backbone.load_state_dict(checkpoint['shared_backbone_state_dict'], strict=False); print("  Loaded shared backbone weights (non-strict).")
            else: print("  Warning: 'shared_backbone_state_dict' not found.")
            # Confirm shared_output_size
            final_layer = next((layer for layer in reversed(model.shared_backbone) if isinstance(layer, nn.Linear)), None)
            if final_layer: model.shared_output_size = final_layer.out_features
            else: model.shared_output_size = model.data_embedding_size + model.task_embedding_size
            print(f"  Model shared_output_size confirmed: {model.shared_output_size}")
        except Exception as e: print(f"Warning: Error loading state dict parts ({e}).")
    return model

# --- Preprocessing Utility --- (Same)
def fit_target_scaler(y_series):
    try: scaler = StandardScaler(); y_reshaped = y_series.values.reshape(-1, 1); scaler.fit(y_reshaped); print("Temporary target scaler fitted."); return scaler
    except Exception as e: print(f"Error fitting target scaler: {e}"); return None

# --- *** NEW Two-Stage Adaptation Function *** ---
def adapt_two_stage_predict(
    new_task_data_path, # Can be few-shot or full dataset path
    target_variable_name,
    test_sample_dict,
    num_samples_for_adapt=-1, # Use -1 or None to use ALL data from new_task_data_path
    # Stage 1 Params
    stage1_lr=1e-3,
    stage1_epochs=30,
    stage1_wd=1e-4,
    stage1_patience=5,
    # Stage 2 Params
    run_stage2_finetune=True, # <<< Control whether to run fine-tuning
    stage2_lr=1e-5, # <<< Very low LR for fine-tuning
    stage2_epochs=50,
    stage2_wd=1e-5, # Lower WD for fine-tuning maybe?
    stage2_patience=7,
    # Common Params
    attention_temp=1.0,
    val_split_ratio=0.2 # Ratio for validation split from the adaptation data
    ):
    """
    Performs two-stage adaptation:
    1. Trains new adaptation layers (projector, query, head) with FROZEN backbone.
    2. Optionally fine-tunes the backbone and adaptation layers with a low LR.
    """
    if not isinstance(test_sample_dict, dict): print("Error: test_sample must be a dict."); return None, {}

    stage1_info = f"Stage1: LR={stage1_lr}, Epochs={stage1_epochs}, WD={stage1_wd}, Patience={stage1_patience}"
    stage2_info = f"Stage2: Enabled={run_stage2_finetune}"
    if run_stage2_finetune: stage2_info += f", LR={stage2_lr}, Epochs={stage2_epochs}, WD={stage2_wd}, Patience={stage2_patience}"

    print(f"\n===== Two-Stage Adaptation (Attention -> Fine-tuning) =====")
    print(f"Adapt data path: {new_task_data_path}, Target: {target_variable_name}")
    adapt_samples_info = f"ALL ({num_samples_for_adapt=})" if num_samples_for_adapt is None or num_samples_for_adapt < 0 else f"{num_samples_for_adapt} samples"
    print(f"Using {adapt_samples_info} for adaptation. Val Split: {val_split_ratio}")
    print(f"Test sample keys: {list(test_sample_dict.keys())}")
    print(stage1_info)
    print(stage2_info)
    print(f"Common: Attn Temp: {attention_temp}")

    # --- Device Selection ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load FULL Adaptation Data & Sample/Split ---
    df_adapt_train = None; df_adapt_val = None; use_validation = False # Initialize
    try:
        df_adapt_full = pd.read_csv(new_task_data_path)
        if df_adapt_full.empty or target_variable_name not in df_adapt_full.columns: raise ValueError("Adapt data empty/target missing.")
        # NaN handling
        for col in df_adapt_full.columns:
             if df_adapt_full[col].isnull().any():
                 if pd.api.types.is_numeric_dtype(df_adapt_full[col]): fill_val = df_adapt_full[col].median(); df_adapt_full[col] = df_adapt_full[col].fillna(fill_val if not pd.isna(fill_val) else 0)
                 else:
                      try: fill_val = df_adapt_full[col].mode()[0]
                      except IndexError: fill_val = 'Unknown'
                      df_adapt_full[col] = df_adapt_full[col].fillna(fill_val)

        # Select samples if num_samples_for_adapt is specified
        if num_samples_for_adapt is not None and num_samples_for_adapt > 0:
            actual_samples = min(num_samples_for_adapt, len(df_adapt_full))
            if actual_samples < num_samples_for_adapt: print(f"Warning: Using {actual_samples} samples (less than requested {num_samples_for_adapt}).")
            df_sampled = df_adapt_full.sample(n=actual_samples, random_state=42)
        else: # Use all data
            df_sampled = df_adapt_full
            actual_samples = len(df_sampled)
            print(f"Using full dataset ({actual_samples} samples) for adaptation.")

        # Split into Training and Validation
        min_samples_for_val = 5 # Need a few samples for meaningful validation
        if actual_samples >= min_samples_for_val and val_split_ratio > 0:
            try:
                df_adapt_train, df_adapt_val = train_test_split(df_sampled, test_size=val_split_ratio, random_state=43)
                use_validation = True
                print(f"Using {len(df_adapt_train)} train, {len(df_adapt_val)} val samples for adaptation stages.")
            except Exception as e:
                print(f"Warning: Error during train/val split ({e}). Using all data for training, no validation.")
                df_adapt_train = df_sampled; df_adapt_val = pd.DataFrame(columns=df_sampled.columns); use_validation = False
        else:
            print(f"Warning: Not enough samples ({actual_samples}) or zero val ratio ({val_split_ratio}) for validation split. Using all data for training.")
            df_adapt_train = df_sampled; df_adapt_val = pd.DataFrame(columns=df_sampled.columns); use_validation = False

    except Exception as e: print(f"Error loading/sampling adaptation data: {e}"); return None, {}

    # --- 2. Load Base Model, Task Map & Freeze for Stage 1 ---
    task_map, task_map_reverse = load_task_map()
    model = load_base_model_for_adaptation(task_map)
    if model is None: print("Error: Base model load failed."); return None, {}
    model.to(device)

    # --- Freeze EVERYTHING initially for Stage 1 ---
    for param in model.parameters(): param.requires_grad = False
    model.eval() # Set entire base model to eval mode initially
    print("Base model loaded and initially frozen for Stage 1.")

    task_embedding_matrix = model.get_task_embedding_weights().to(device)
    if task_embedding_matrix is None or task_embedding_matrix.shape[0] == 0: print("Error: No pre-trained task embeddings found."); return None, {}
    num_source_tasks = task_embedding_matrix.shape[0]
    print(f"Using {num_source_tasks} existing task embeddings for attention on {device}.")

    # --- 3. Preprocess Adaptation Data (Fit NEW preprocessor) ---
    X_fs_train_p = None; X_fs_val_p = None; current_adapt_input_size = 0; adapt_preprocessor = None; adapt_f_names = []
    try:
        cols_to_drop = [target_variable_name] + [col for col in ['Unnamed: 0', 'Product_id', 'Sale'] if col in df_adapt_train.columns and col != target_variable_name]
        X_fs_train = df_adapt_train.drop(columns=cols_to_drop, errors='ignore'); y_fs_train = df_adapt_train[target_variable_name]
        X_fs_val = df_adapt_val.drop(columns=cols_to_drop, errors='ignore') if not df_adapt_val.empty else pd.DataFrame(columns=X_fs_train.columns)
        y_fs_val = df_adapt_val[target_variable_name] if not df_adapt_val.empty else pd.Series(dtype=y_fs_train.dtype)
        num_f = X_fs_train.select_dtypes(include=np.number).columns.tolist(); cat_f = X_fs_train.select_dtypes(include=['object', 'category']).columns.tolist()
        adapt_f_names = num_f + cat_f
        if not adapt_f_names: print("Error: No features found in adaptation data."); return None, {}
        transformers_adapt = []
        if num_f: transformers_adapt.append(('num', StandardScaler(), num_f))
        if cat_f: transformers_adapt.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_f))
        adapt_preprocessor = ColumnTransformer(transformers=transformers_adapt, remainder='drop')
        X_fs_train_p = adapt_preprocessor.fit_transform(X_fs_train)
        X_fs_val_p = adapt_preprocessor.transform(X_fs_val) if not df_adapt_val.empty else np.array([]).reshape(0, X_fs_train_p.shape[1])
        current_adapt_input_size = X_fs_train_p.shape[1]
        print(f"Preprocessor fitted on adapt train data ({current_adapt_input_size} features).")
    except Exception as e: print(f"Error preprocessing adaptation data: {e}"); return None, {}

    # --- 4. Define Task Type, Target Scaler/Encoder, Create NEW Adaptation Layers ---
    y_train_tensor = None; y_val_tensor = None; criterion = None; adapt_label_map = None; adapt_y_scaler = None
    try:
        adapt_task_type='regression'; adapt_output_size=1; criterion=nn.MSELoss();
        is_classification = False
        if pd.api.types.is_string_dtype(y_fs_train) or pd.api.types.is_categorical_dtype(y_fs_train): is_classification = True
        elif pd.api.types.is_integer_dtype(y_fs_train) and y_fs_train.nunique() < 15 and len(y_fs_train) > 0: is_classification = True

        if is_classification:
            adapt_task_type = 'classification'
            y_train_numeric, train_labels = pd.factorize(y_fs_train, sort=True)
            adapt_label_map = {i: L for i, L in enumerate(train_labels)}
            adapt_output_size = len(train_labels); test_label_map = {L: i for i, L in adapt_label_map.items()}
            y_val_numeric = y_fs_val.map(test_label_map).fillna(-1).astype(int) if not df_adapt_val.empty else np.array([], dtype=int)
            y_train_tensor = torch.tensor(y_train_numeric, dtype=torch.long).to(device)
            y_val_tensor = torch.tensor(y_val_numeric, dtype=torch.long).to(device)
            criterion=nn.CrossEntropyLoss(ignore_index=-1)
            print(f"Adapt task type inferred as Classification. Labels: {adapt_label_map}")
        else: # Regression
            adapt_task_type = 'regression'
            y_train_numeric = pd.to_numeric(y_fs_train); y_val_numeric = pd.to_numeric(y_fs_val) if not df_adapt_val.empty else pd.Series(dtype=float)
            adapt_y_scaler = fit_target_scaler(y_train_numeric)
            if adapt_y_scaler is None: raise ValueError("Adapt target scaler failed.")
            y_train_scaled = adapt_y_scaler.transform(y_train_numeric.values.reshape(-1, 1));
            y_val_scaled = adapt_y_scaler.transform(y_val_numeric.values.reshape(-1, 1)) if not df_adapt_val.empty else np.array([]).reshape(0, 1)
            y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).to(device)
            y_val_tensor = torch.tensor(y_val_scaled, dtype=torch.float32).to(device)
            criterion=nn.MSELoss()
            print(f"Adapt task type inferred as Regression.")
        print(f"Adapt Output Size: {adapt_output_size}")
    except Exception as e: print(f"Error in Target Prep: {e}"); return None, {}

    # Create NEW adaptation layers
    adapt_projector = nn.Linear(current_adapt_input_size, model.data_embedding_size).to(device)
    query_projector = nn.Linear(model.shared_output_size, model.task_embedding_size).to(device)
    final_adapt_head = nn.Linear(model.shared_output_size + model.task_embedding_size, adapt_output_size).to(device)
    for layer in [adapt_projector, query_projector, final_adapt_head]: nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)
    print(f"Created new adaptation layers (on {device}): Input Projector, Query Projector, Final Head.")

    # Convert feature data to tensors
    X_fs_train_t = torch.tensor(X_fs_train_p, dtype=torch.float32).to(device)
    X_fs_val_t = torch.tensor(X_fs_val_p, dtype=torch.float32).to(device) if use_validation and X_fs_val_p.size > 0 else None

    # ==============================================================
    # --- Stage 1: Train Adaptation Layers w/ Frozen Backbone ---
    # ==============================================================
    print(f"\n--- Starting Adaptation Stage 1: Training New Layers (Backbone Frozen) ---")
    stage1_params = list(adapt_projector.parameters()) + list(query_projector.parameters()) + list(final_adapt_head.parameters())
    optimizer_s1 = optim.AdamW(stage1_params, lr=stage1_lr, weight_decay=stage1_wd)
    print(f"Stage 1 Optimizer: LR={stage1_lr}, WD={stage1_wd}. Training {sum(p.numel() for p in stage1_params)} params.")

    best_s1_val_loss = float('inf'); epochs_no_improve_s1 = 0; best_s1_adapt_layers_state = None
    stage1_start_time = time.time()

    for epoch in range(stage1_epochs):
        epoch_start_time = time.time()
        # Set modes: train new layers, keep base model frozen in eval
        adapt_projector.train(); query_projector.train(); final_adapt_head.train()
        model.eval() # Keep entire base model (backbone + embeddings) in eval

        optimizer_s1.zero_grad()

        # Forward Pass (Frozen Backbone)
        try:
            data_embedding_train = torch.relu(adapt_projector(X_fs_train_t))
            avg_task_embedding = task_embedding_matrix.mean(dim=0, keepdim=True)
            # Get features from FROZEN backbone
            features_train = model.forward_for_adaptation(data_embedding_train, avg_task_embedding, backbone_requires_grad=False)
            query_train = torch.relu(query_projector(features_train))
            attn_scores = torch.matmul(query_train, task_embedding_matrix.t())
            attn_weights = F.softmax(attn_scores / attention_temp, dim=1)
            context_vector_train = torch.matmul(attn_weights, task_embedding_matrix)
            final_head_input_train = torch.cat([features_train, context_vector_train], dim=1)
            predictions_scaled = final_adapt_head(final_head_input_train)
        except Exception as e: print(f"Stage 1 Error (Fwd) Epoch {epoch+1}: {e}"); continue

        # Calculate Loss
        try:
            if adapt_task_type == 'regression': loss = criterion(predictions_scaled, y_train_tensor)
            else: loss = criterion(predictions_scaled, y_train_tensor)
        except Exception as e: print(f"Stage 1 Error (Loss) Epoch {epoch+1}: {e}"); continue

        # Backward Pass & Optimize (Only updates new layers)
        try:
            loss.backward()
            optimizer_s1.step()
        except Exception as e: print(f"Stage 1 Error (Bwd) Epoch {epoch+1}: {e}"); continue

        # --- Stage 1 Validation ---
        current_s1_val_loss = float('inf')
        if use_validation and X_fs_val_t is not None:
            adapt_projector.eval(); query_projector.eval(); final_adapt_head.eval()
            model.eval() # Base model remains in eval
            with torch.no_grad():
                try:
                    data_embedding_val = torch.relu(adapt_projector(X_fs_val_t))
                    avg_task_embedding_val = task_embedding_matrix.mean(dim=0, keepdim=True)
                    features_val = model.forward_for_adaptation(data_embedding_val, avg_task_embedding_val, backbone_requires_grad=False)
                    query_val = torch.relu(query_projector(features_val))
                    attn_scores_val = torch.matmul(query_val, task_embedding_matrix.t())
                    attn_weights_val = F.softmax(attn_scores_val / attention_temp, dim=1)
                    context_vector_val = torch.matmul(attn_weights_val, task_embedding_matrix)
                    final_head_input_val = torch.cat([features_val, context_vector_val], dim=1)
                    val_outputs_scaled = final_adapt_head(final_head_input_val)
                    if adapt_task_type == 'regression': val_loss = criterion(val_outputs_scaled, y_val_tensor)
                    else: val_loss = criterion(val_outputs_scaled, y_val_tensor)
                    current_s1_val_loss = val_loss.item()
                except Exception as e: print(f"Stage 1 Error (Val) Epoch {epoch+1}: {e}"); current_s1_val_loss = float('inf')

            # Stage 1 Early Stopping Check
            if current_s1_val_loss < best_s1_val_loss:
                best_s1_val_loss = current_s1_val_loss; epochs_no_improve_s1 = 0
                best_s1_adapt_layers_state = { # Only save the layers trained in this stage
                    'projector': copy.deepcopy(adapt_projector.state_dict()),
                    'query_projector': copy.deepcopy(query_projector.state_dict()),
                    'head': copy.deepcopy(final_adapt_head.state_dict())
                }
            else: epochs_no_improve_s1 += 1
            if epochs_no_improve_s1 >= stage1_patience:
                print(f"Stage 1 early stopping at epoch {epoch+1}. Best Val Loss: {best_s1_val_loss:.6f}"); break

        epoch_duration_sec = time.time() - epoch_start_time
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == stage1_epochs - 1:
            print(f"  S1 Epoch [{epoch+1}/{stage1_epochs}], Train Loss: {loss.item():.6f}", end="")
            if use_validation: print(f", Val Loss: {current_s1_val_loss:.6f}", end="")
            print(f", Time: {epoch_duration_sec:.2f}s")
    # --- End Stage 1 Epoch Loop ---

    stage1_duration_sec = time.time() - stage1_start_time
    print(f"--- Adaptation Stage 1 finished. Time: {stage1_duration_sec:.2f}s ---")

    # Load the best adaptation layers found in Stage 1
    if use_validation and best_s1_adapt_layers_state:
        print("Loading best adaptation layers from Stage 1.")
        adapt_projector.load_state_dict(best_s1_adapt_layers_state['projector'])
        query_projector.load_state_dict(best_s1_adapt_layers_state['query_projector'])
        final_adapt_head.load_state_dict(best_s1_adapt_layers_state['head'])
    else:
        print("Using final adaptation layers from Stage 1 (no validation improvement or no validation set).")

    # ==============================================================
    # --- Stage 2: Fine-tune Full Model (Optional) ---
    # ==============================================================
    best_s2_val_loss = float('inf'); epochs_no_improve_s2 = 0; best_s2_full_state = None

    if run_stage2_finetune:
        print(f"\n--- Starting Adaptation Stage 2: Fine-tuning Backbone + Adaptation Layers ---")
        # --- *** Unfreeze Backbone *** ---
        finetune_params_s2 = 0
        for name, param in model.shared_backbone.named_parameters():
            param.requires_grad = True
            finetune_params_s2 += param.numel()
        print(f"Unfrozen {finetune_params_s2} backbone parameters for Stage 2.")

        # Define optimizer for Stage 2 (includes backbone and adapt layers)
        stage2_param_groups = [
            {'params': adapt_projector.parameters(), 'lr': stage2_lr}, # Use fine-tune LR for adapt layers too? Or stage1_lr? Let's try stage2_lr.
            {'params': query_projector.parameters(), 'lr': stage2_lr},
            {'params': final_adapt_head.parameters(), 'lr': stage2_lr},
            {'params': model.shared_backbone.parameters(), 'lr': stage2_lr} # Use fine-tune LR
        ]
        optimizer_s2 = optim.AdamW(stage2_param_groups, weight_decay=stage2_wd)
        print(f"Stage 2 Optimizer: LR={stage2_lr}, WD={stage2_wd}.")

        stage2_start_time = time.time()
        best_s2_val_loss = float('inf'); epochs_no_improve_s2 = 0; best_s2_full_state = None

        for epoch in range(stage2_epochs):
            epoch_start_time = time.time()
            # Set modes: train backbone and adapt layers, keep embeddings eval
            adapt_projector.train(); query_projector.train(); final_adapt_head.train()
            model.shared_backbone.train()
            model.task_embeddings.eval()

            optimizer_s2.zero_grad()

            # Forward Pass (Backbone requires grad)
            try:
                data_embedding_train = torch.relu(adapt_projector(X_fs_train_t))
                avg_task_embedding = task_embedding_matrix.mean(dim=0, keepdim=True)
                features_train = model.forward_for_adaptation(data_embedding_train, avg_task_embedding, backbone_requires_grad=True) # <<< Grads ON
                query_train = torch.relu(query_projector(features_train))
                attn_scores = torch.matmul(query_train, task_embedding_matrix.t())
                attn_weights = F.softmax(attn_scores / attention_temp, dim=1)
                context_vector_train = torch.matmul(attn_weights, task_embedding_matrix)
                final_head_input_train = torch.cat([features_train, context_vector_train], dim=1)
                predictions_scaled = final_adapt_head(final_head_input_train)
            except Exception as e: print(f"Stage 2 Error (Fwd) Epoch {epoch+1}: {e}"); continue

            # Calculate Loss
            try:
                if adapt_task_type == 'regression': loss = criterion(predictions_scaled, y_train_tensor)
                else: loss = criterion(predictions_scaled, y_train_tensor)
            except Exception as e: print(f"Stage 2 Error (Loss) Epoch {epoch+1}: {e}"); continue

            # Backward Pass & Optimize (Updates backbone AND adapt layers)
            try:
                loss.backward()
                optimizer_s2.step()
            except Exception as e: print(f"Stage 2 Error (Bwd) Epoch {epoch+1}: {e}"); continue

            # --- Stage 2 Validation ---
            current_s2_val_loss = float('inf')
            if use_validation and X_fs_val_t is not None:
                adapt_projector.eval(); query_projector.eval(); final_adapt_head.eval()
                model.shared_backbone.eval() # <<< Backbone eval
                model.task_embeddings.eval()
                with torch.no_grad():
                    try:
                        # Forward pass for validation (Frozen Backbone)
                        data_embedding_val = torch.relu(adapt_projector(X_fs_val_t))
                        avg_task_embedding_val = task_embedding_matrix.mean(dim=0, keepdim=True)
                        features_val = model.forward_for_adaptation(data_embedding_val, avg_task_embedding_val, backbone_requires_grad=False)
                        query_val = torch.relu(query_projector(features_val))
                        attn_scores_val = torch.matmul(query_val, task_embedding_matrix.t())
                        attn_weights_val = F.softmax(attn_scores_val / attention_temp, dim=1)
                        context_vector_val = torch.matmul(attn_weights_val, task_embedding_matrix)
                        final_head_input_val = torch.cat([features_val, context_vector_val], dim=1)
                        val_outputs_scaled = final_adapt_head(final_head_input_val)
                        if adapt_task_type == 'regression': val_loss = criterion(val_outputs_scaled, y_val_tensor)
                        else: val_loss = criterion(val_outputs_scaled, y_val_tensor)
                        current_s2_val_loss = val_loss.item()
                    except Exception as e: print(f"Stage 2 Error (Val) Epoch {epoch+1}: {e}"); current_s2_val_loss = float('inf')

                # Stage 2 Early Stopping Check
                if current_s2_val_loss < best_s2_val_loss:
                    best_s2_val_loss = current_s2_val_loss; epochs_no_improve_s2 = 0
                    best_s2_full_state = { # Save state of all fine-tuned parts
                        'projector': copy.deepcopy(adapt_projector.state_dict()),
                        'query_projector': copy.deepcopy(query_projector.state_dict()),
                        'head': copy.deepcopy(final_adapt_head.state_dict()),
                        'backbone': copy.deepcopy(model.shared_backbone.state_dict())
                    }
                else: epochs_no_improve_s2 += 1
                if epochs_no_improve_s2 >= stage2_patience:
                    print(f"Stage 2 early stopping at epoch {epoch+1}. Best Val Loss: {best_s2_val_loss:.6f}"); break

            epoch_duration_sec = time.time() - epoch_start_time
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == stage2_epochs - 1:
                print(f"  S2 Epoch [{epoch+1}/{stage2_epochs}], Train Loss: {loss.item():.6f}", end="")
                if use_validation: print(f", Val Loss: {current_s2_val_loss:.6f}", end="")
                print(f", Time: {epoch_duration_sec:.2f}s")
        # --- End Stage 2 Epoch Loop ---

        stage2_duration_sec = time.time() - stage2_start_time
        print(f"--- Adaptation Stage 2 finished. Time: {stage2_duration_sec:.2f}s ---")

        # Load the best overall state from Stage 2 if it ran and improved
        if use_validation and best_s2_full_state:
            print("Loading best state from Stage 2 (fine-tuning).")
            adapt_projector.load_state_dict(best_s2_full_state['projector'])
            query_projector.load_state_dict(best_s2_full_state['query_projector'])
            final_adapt_head.load_state_dict(best_s2_full_state['head'])
            model.shared_backbone.load_state_dict(best_s2_full_state['backbone'])
        else:
             print("Using final state from Stage 2 (no validation improvement or no validation set).")
    else:
        print("\n--- Skipping Adaptation Stage 2 (Fine-tuning) ---")
        # If Stage 2 didn't run, the best state is from Stage 1 (adapt layers loaded already)

    # ==============================================================
    # --- Final Prediction ---
    # ==============================================================
    print("\n--- Performing Final Prediction ---")
    # --- Ensure correct eval modes ---
    adapt_projector.eval(); query_projector.eval(); final_adapt_head.eval()
    model.shared_backbone.eval()
    model.task_embeddings.eval()

    # Preprocess Test Sample
    try:
        test_df = pd.DataFrame([test_sample_dict])
        test_df_proc = test_df.drop(columns=[col for col in ['Unnamed: 0', 'Product_id', 'Sale'] if col in test_df.columns], errors='ignore')
        test_df_ordered = test_df_proc[adapt_f_names]
        test_p = adapt_preprocessor.transform(test_df_ordered)
        test_t = torch.tensor(test_p, dtype=torch.float32).to(device)
    except KeyError as e: print(f"Error: Feature mismatch in test sample: {e}"); return None, {}
    except Exception as e: print(f"Error preprocessing test sample: {e}"); return None, {}

    # Predict
    final_prediction = None; attention_weights_dict = {}
    with torch.no_grad():
        try:
            data_embedding_test = torch.relu(adapt_projector(test_t))
            avg_task_embedding_test = task_embedding_matrix.mean(dim=0, keepdim=True)
            features_test = model.forward_for_adaptation(data_embedding_test, avg_task_embedding_test, backbone_requires_grad=False)
            query_test = torch.relu(query_projector(features_test))
            attn_scores_test = torch.matmul(query_test, task_embedding_matrix.t())
            attn_weights_test = F.softmax(attn_scores_test / attention_temp, dim=1)
            context_vector_test = torch.matmul(attn_weights_test, task_embedding_matrix)
            final_head_input_test = torch.cat([features_test, context_vector_test], dim=1)
            prediction_raw_scaled = final_adapt_head(final_head_input_test)
        except Exception as e: print(f"Error during final prediction forward pass: {e}"); return None, {}

        print("\nAttention Weights for Test Sample:")
        weights_list = attn_weights_test.squeeze().tolist()
        if num_source_tasks == 1: weights_list = [weights_list]
        for i, weight in enumerate(weights_list):
             task_id_str = task_map_reverse.get(i, f"Task_{i}_Unknown")
             print(f"  Task '{task_id_str}' (Index {i}): {weight:.4f}")
             attention_weights_dict[task_id_str] = round(weight, 4)

    # Post-process Prediction
    try:
        if adapt_task_type == 'classification':
            probs = F.softmax(prediction_raw_scaled, dim=1); pred_prob, pred_idx = torch.max(probs, dim=1)
            pred_idx_item = pred_idx.item(); prediction_final = adapt_label_map.get(pred_idx_item, f"UnknownIndex_{pred_idx_item}"); confidence = pred_prob.item()
            print(f"\nPredicted Label (Two-Stage Adapt): {prediction_final} (Index: {pred_idx_item}, Confidence: {confidence:.4f})")
        else: # Regression
            prediction_scaled = prediction_raw_scaled.cpu().item()
            if adapt_y_scaler: prediction_final = adapt_y_scaler.inverse_transform(np.array([[prediction_scaled]]))[0][0]; print(f"\nPredicted Value (Original Scale): {prediction_final:.4f}")
            else: prediction_final = prediction_scaled; print(f"\nPredicted Value (Scaled - No Scaler): {prediction_final:.4f}")
    except Exception as e: print(f"Error during prediction post-processing: {e}")

    # Cleanup
    del model, adapt_projector, query_projector, final_adapt_head, optimizer_s1
    if 'optimizer_s2' in locals(): del optimizer_s2
    del X_fs_train_t, y_train_tensor, X_fs_val_t, y_val_tensor, test_t
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return prediction_final, attention_weights_dict


# --- Example Usage ---
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    STATE_DIR = os.path.join(script_dir, "ai_state_contextual")

    # --- Configuration for Adaptation ---
    ADAPT_DATA_PATH = "/content/Cellphone.csv" # <<< Path to NEW task data (can be full dataset)
    ADAPT_TARGET_NAME = "Price"                # <<< Target column name
    NUM_SAMPLES = 100                          # <<< Use -1 or None to use ALL data, or set N for few-shot

    # Stage 1 (Adapt Layers)
    STAGE1_LR = 5e-3      # LR for new layers (projector, query, head)
    STAGE1_EPOCHS = 1000    # Max epochs for stage 1
    STAGE1_WD = 1e-4
    STAGE1_PATIENCE = 7

    # Stage 2 (Fine-tuning)
    RUN_STAGE2 = True      # <<< Set to True to enable fine-tuning stage
    STAGE2_LR = 2e-4       # <<< Very low LR for fine-tuning backbone + adapt layers
    STAGE2_EPOCHS = 1000     # Max epochs for stage 2
    STAGE2_WD = 1e-5
    STAGE2_PATIENCE = 10   # Maybe more patience for fine-tuning

    # Common
    ATTENTION_TEMP = 0.7
    VALIDATION_SPLIT_RATIO = 0.2 # Use 20% of adapt data for validation in both stages

    # Example Test Sample
    TEST_DATA_SAMPLE = {
        'Product_id': 1206, 'Sale': 4408, 'weight': 178.0, 'resoloution': 5.46,
        'ppi': 538.0, 'cpu core': 4.0, 'cpu freq': 1.875, 'internal mem': 128.0,
        'ram': 6.0, 'RearCam': 12.0, 'Front_Cam': 16.0, 'battery': 4080.0, 'thickness': 8.4
    }
    if ADAPT_TARGET_NAME in TEST_DATA_SAMPLE: del TEST_DATA_SAMPLE[ADAPT_TARGET_NAME]

    # Update paths
    MODEL_STATE_PATH = os.path.join(STATE_DIR, MODEL_STATE_FILENAME)
    METADATA_PATH = os.path.join(STATE_DIR, METADATA_FILENAME)
    TASK_MAP_PATH = os.path.join(STATE_DIR, TASK_MAP_FILENAME)
    PREPROCESSOR_DIR_ABS = os.path.join(STATE_DIR, PREPROCESSOR_SUBDIR)

    # --- Run Adaptation ---
    if not os.path.exists(STATE_DIR): print(f"Error: State directory '{STATE_DIR}' not found.")
    elif not os.path.exists(MODEL_STATE_PATH): print(f"Error: Model state file '{MODEL_STATE_FILENAME}' not found.")
    elif not os.path.exists(ADAPT_DATA_PATH): print(f"Error: Adaptation dataset not found at '{ADAPT_DATA_PATH}'.")
    else:
        final_prediction, attention_weights = adapt_two_stage_predict(
            new_task_data_path=ADAPT_DATA_PATH,
            target_variable_name=ADAPT_TARGET_NAME,
            test_sample_dict=TEST_DATA_SAMPLE,
            num_samples_for_adapt=NUM_SAMPLES,
            stage1_lr=STAGE1_LR,
            stage1_epochs=STAGE1_EPOCHS,
            stage1_wd=STAGE1_WD,
            stage1_patience=STAGE1_PATIENCE,
            run_stage2_finetune=RUN_STAGE2,
            stage2_lr=STAGE2_LR,
            stage2_epochs=STAGE2_EPOCHS,
            stage2_wd=STAGE2_WD,
            stage2_patience=STAGE2_PATIENCE,
            attention_temp=ATTENTION_TEMP,
            val_split_ratio=VALIDATION_SPLIT_RATIO
        )
        if final_prediction is not None:
            print(f"\n====================================")
            print(f"Final Adaptation Result (Two-Stage): {final_prediction}")
            print(f"Attention distribution: {attention_weights}")
            print(f"====================================")
        else:
            print("\nAdaptation process failed.")
