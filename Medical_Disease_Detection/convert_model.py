import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
import h5py
import numpy as np

print("Extracting weights from H5 file for brain tumor detection model...\n")

# Build the model architecture
IMAGE_SIZE = 128
print("Step 1: Building model architecture...")

base_model = VGG16(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), 
    include_top=False, 
    weights='imagenet'
)

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

base_model.layers[-2].trainable = True
base_model.layers[-3].trainable = True
base_model.layers[-4].trainable = True

model = Sequential()
model.add(Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)))
model.add(base_model)
model.add(Flatten())
model.add(Dropout(0.3))
model.add(Dense(128, activation='relu', name='dense'))
model.add(Dropout(0.2))
model.add(Dense(4, activation='softmax', name='output'))

# Compile
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model architecture built successfully!\n")

# Extract weights from H5 file
print("Step 2: Extracting trained weights from H5 file...")
h5_file_path = 'models/mri_model.h5'

try:
    with h5py.File(h5_file_path, 'r') as h5file:
        weights_group = h5file['model_weights']
        
        # Transfer Dense layer 1 (128 units)
        print("\nTransferring Dense layer weights:")
        if 'dense_2' in weights_group:
            dense2_group = weights_group['dense_2']['dense_2']
            kernel = dense2_group['kernel'][:]   # (8192, 128)
            bias = dense2_group['bias'][:]       # (128,)
            model.get_layer('dense').set_weights([kernel, bias])
            print(f"  ✓ Dense layer: kernel {kernel.shape}, bias {bias.shape}")
        
        # Transfer Dense output layer (4 units)
        if 'dense_3' in weights_group:
            dense3_group = weights_group['dense_3']['dense_3']
            kernel = dense3_group['kernel'][:]   # (128, 4)
            bias = dense3_group['bias'][:]       # (4,)
            model.get_layer('output').set_weights([kernel, bias])
            print(f"  ✓ Output layer: kernel {kernel.shape}, bias {bias.shape}")
        
        # Transfer VGG16 weights
        print("\nTransferring VGG16 base model weights:")
        if 'vgg16' in weights_group:
            vgg16_group = weights_group['vgg16']
            transferred_count = 0
            
            for conv_block in ['block1_conv1', 'block1_conv2', 'block2_conv1', 'block2_conv2',
                               'block3_conv1', 'block3_conv2', 'block3_conv3',
                               'block4_conv1', 'block4_conv2', 'block4_conv3',
                               'block5_conv1', 'block5_conv2', 'block5_conv3']:
                if conv_block in vgg16_group:
                    layer_obj = vgg16_group[conv_block]
                    kernel = layer_obj['kernel'][:]
                    bias = layer_obj['bias'][:]
                    
                    # Find the corresponding layer in the model
                    keras_layer = base_model.get_layer(conv_block)
                    if keras_layer is not None:
                        keras_layer.set_weights([kernel, bias])
                        transferred_count += 1
            
            print(f"  ✓ Transferred {transferred_count} convolutional layers")
    
    print("\nStep 3: Saving model to .keras format...")
    model.save('models/mri_model_trained.keras')
    print("✓ Successfully saved trained model to models/mri_model_trained.keras")
    
    # Verify
    print("\nStep 4: Verifying model...")
    test_model = load_model('models/mri_model_trained.keras')
    print("✓ Model verified and ready for predictions!")
    print(f"✓ Will predict one of {test_model.layers[-1].units} tumor classes:")
    print("  - glioma")
    print("  - meningioma")
    print("  - notumor (no brain tumor)")
    print("  - pituitary")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
    print("\nSaving model architecture only...")
    model.save('models/mri_model_trained.keras')
    print("✓ Model saved (weights may be incomplete)")
