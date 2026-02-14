import os
from huggingface_hub import HfApi

def upload_project():
    # Configuration
    repo_id = "impana055/redwine"
    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    print(f"--- Hugging Face Upload Tool ---")
    print(f"Target Space: {repo_id}")
    
    # Get token
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("\nTo upload, you need a Hugging Face Access Token with 'WRITE' permission.")
        print("Get your token at: https://huggingface.co/settings/tokens")
        token = input("\nPlease enter your Hugging Face Token: ").strip()
    
    if not token:
        print("Error: No token provided. Upload aborted.")
        return

    api = HfApi()
    
    print("\nUploading project files...")
    try:
        # Upload the entire folder
        api.upload_folder(
            folder_path=project_dir,
            repo_id=repo_id,
            repo_type="space",
            token=token,
            # Ignore git and agent related folders
            ignore_patterns=[".git/*", ".gemini/*", ".agent/*", "__pycache__/*", "*.pyc"]
        )
        print("\n✅ SUCCESS! All files (including artifacts) have been uploaded.")
        print(f"View your Space here: https://huggingface.co/spaces/{repo_id}")
    except Exception as e:
        print(f"\n❌ Error during upload: {str(e)}")

if __name__ == "__main__":
    upload_project()
