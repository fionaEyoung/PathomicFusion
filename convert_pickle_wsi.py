import pickle, os, h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

fpath = 'data/picklefiles/data_without_methylation/path/hnsc5cv_resnet_transcriptomics_roi_1.pkl'
wsi_embeds_dir = 'data/trident_processed_1083429/20x_512px_0px_overlap/slide_features_titan'

h5files = {fname[:12]:fname for fname in os.listdir(wsi_embeds_dir)}
print(f"Found {len(h5files)} WSI embeddings in {wsi_embeds_dir}")

with open(fpath, 'rb') as f:
    data = pickle.load(f)
    
ids = data['pat2img'].keys()

# Load embeddings
WSI_embeddings = {}
wsi_embed_size = None

for pat, fname in h5files.items():
    with h5py.File(os.path.join(wsi_embeds_dir, fname), 'r') as f:
        WSI_embeddings[pat] = f['features'][:]
        if wsi_embed_size is None:
            wsi_embed_size = len(WSI_embeddings[pat])
            
print(f"Before conversion:", 
    "split 1, train:\t" 
    f"{len(data['cv_splits'][1]['train']['x_patname'])} items, {len(set(data['cv_splits'][1]['train']['x_patname']))} unique patient names, embeddings shape: {data['cv_splits'][1]['train']['x_path'].shape}",
    "split 1, test:\t"
    f"{len(data['cv_splits'][1]['test']['x_patname'])} items, {len(set(data['cv_splits'][1]['test']['x_patname']))} unique patient names, embeddings shape: {data['cv_splits'][1]['test']['x_path'].shape}",
    sep='\n'
)
# loop through splits, then train/test. Within each, replace the first x_path value (for a given x_pat) with WSI embdedding, delete remaining duplicates
for split in tqdm(data['cv_splits']):
    for part in ['train', 'test']:
        df = pd.DataFrame({
            k: list(v.squeeze()) 
            if isinstance(v, np.ndarray) 
            else v 
            for k, v in data['cv_splits'][split][part].items()
        })
        df = df.drop_duplicates(subset=['x_patname'])
        df['x_path'] = df['x_patname'].map(WSI_embeddings)
        
        npats = len(df)
        shapes = {
            'x_patname': npats,
            'x_path': (npats, 1, wsi_embed_size),
            'x_omic': (npats, -1),
            'e': (npats,),
            't': (npats, 1),
            'y': (npats, 1)
        }

        # convert back to dict of numpy arrays (undo squeeze)
        data['cv_splits'][split][part] = { 
            k: np.array(v).reshape(shapes[k]) 
            if isinstance(shapes[k], tuple) 
            else v 
            for k, v in df.to_dict(orient='list').items() 
        }

print(f"After conversion:", 
    "split 1, train:\t" 
    f"{len(data['cv_splits'][1]['train']['x_patname'])} items, {len(set(data['cv_splits'][1]['train']['x_patname']))} unique patient names, embeddings shape: {data['cv_splits'][1]['train']['x_path'].shape}",
    "split 1, test:\t"
    f"{len(data['cv_splits'][1]['test']['x_patname'])} items, {len(set(data['cv_splits'][1]['test']['x_patname']))} unique patient names, embeddings shape: {data['cv_splits'][1]['test']['x_path'].shape}",
    sep='\n'
)

new_path = fpath.replace('resnet', 'trident')

with open(new_path, 'wb') as f:
    pickle.dump(data, f)
