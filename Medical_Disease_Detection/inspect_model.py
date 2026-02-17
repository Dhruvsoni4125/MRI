import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import h5py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
import json

# Inspect the H5 file structure
h5_path = 'models/mri_model.h5'
print(f"Inspecting H5 file: {h5_path}\n")

with h5py.File(h5_path, 'r') as f:
    print("Top level keys:")
    print(list(f.keys()))
    
    # Check for model config
    if 'model_config' in f.attrs:
        config_str = f.attrs['model_config']
        if isinstance(config_str, bytes):
            config_str = config_str.decode('utf-8')
        print("\nModel config found:")
        config = json.loads(config_str)
        print(f"Number of layers: {len(config.get('config', {}).get('layers', []))}")
        for i, layer in enumerate(config.get('config', {}).get('layers', [])):
            print(f"  Layer {i}: {layer.get('class_name')} - {layer.get('config', {}).get('name', 'N/A')}")
    
    # Check for model_weights
    if 'model_weights' in f:
        print("\nModel weights group exists")
        weights_group = f['model_weights']
        print(f"Weight layer groups: {list(weights_group.keys())}")
    
    # List all attributes
    print("\nFile attributes:")
    for attr_name in f.attrs:
        print(f"  {attr_name}")
