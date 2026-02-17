import h5py
import numpy as np

h5_path = 'models/mri_model.h5'

print("Detailed H5 file weight analysis:\n")

with h5py.File(h5_path, 'r') as f:
    weights_group = f['model_weights']
    
    print("All weight groups:")
    for group_name in weights_group.keys():
        print(f"\n{group_name}:")
        group = weights_group[group_name]
        for key in group.keys():
            obj = group[key]
            if isinstance(obj, h5py.Dataset):
                print(f"  {key}: shape={obj.shape}, dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"  {key}: [GROUP]")
                for subkey in obj.keys():
                    subobj = obj[subkey]
                    if isinstance(subobj, h5py.Dataset):
                        print(f"    {subkey}: shape={subobj.shape}, dtype={subobj.dtype}")
