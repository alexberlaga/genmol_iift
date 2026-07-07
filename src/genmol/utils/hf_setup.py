import os
import socket

def configure_hf_offline_mode(required_repos: list[str]):
    """
    - If all repos are cached locally → force offline mode
    - If some are missing → check internet
      - If internet available → proceed normally (will download)
      - If no internet → raise a clear error listing what's missing
    """
    def _is_cached(repo_id: str) -> bool:
        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        hub_dir = os.path.join(hf_home, "hub")
        model_dir = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"))
        snapshots = os.path.join(model_dir, "snapshots")
        if not os.path.isdir(snapshots):
            return False
        # Check at least one snapshot has files in it
        for commit in os.listdir(snapshots):
            if os.listdir(os.path.join(snapshots, commit)):
                return True
        return False

    def _has_internet(host="huggingface.co", port=443, timeout=3) -> bool:
        try:
            socket.setdefaulttimeout(timeout)
            socket.create_connection((host, port))
            return True
        except OSError:
            return False

    missing = [r for r in required_repos if not _is_cached(r)]

    if not missing:
        # Everything is cached — safe to go offline
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        print("All models cached. Running in offline mode.")
    elif _has_internet():
        # Missing some models but internet is available — let HF download them
        print(f"Missing from cache: {missing}. Internet available, will download.")
    else:
        raise EnvironmentError(
            f"No internet access and the following models are not cached:\n"
            + "\n".join(f"  - {r}" for r in missing) + "\n"
            "Run once on a machine with internet, or set HF_HOME to a shared cache."
        )
