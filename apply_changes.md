
How to set up a git repo and apply the WSI embedding changes (setting up the repo means you can revert all changes and get back to your previous state)

**Initialize a Git Repository**:

If you haven't already, navigate to your project directory and initialize a git repository:
```bash
cd /path/to/PathomicFusion
git init
```
   
Copy the file .gitignore from the Google Drive folder into the PathomicFusion directory

**Make a commit to track your current state**:

```bash
git add .
git commit -m "Initial commit - tracking current state"
```

**Create a new branch for the WSI embedding changes** and switch to it:

```bash
git checkout -b wsi_embeddings
```

**Apply the changes**:

Copy the wsi_changes.patch file from the Google Drive folder into the PathomicFusion directory, then apply the patch:
```bash
git apply wsi_changes.patch
```
