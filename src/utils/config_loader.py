import yaml
import os
from types import SimpleNamespace

class AppConfig:
    """Central Configuration Class. Loads settings and provides absolute paths."""
    
    def __init__(self):
        # Project root is always the folder containing "src"
        self.project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        self._load_yaml()
        self._setup_paths()

    def _load_yaml(self):
        config_dir = os.path.join(self.project_root, "configs")
        with open(os.path.join(config_dir, "config.yaml"), "r") as f:
            self._raw_config = yaml.safe_load(f)
        with open(os.path.join(config_dir, "mappings.yaml"), "r") as f:
            self.mappings = yaml.safe_load(f)

    def _setup_paths(self):
        self.active_mode = self._raw_config["active_mode"]
        mode_config = self._raw_config["modes"][self.active_mode]
        
        # Build data directory from project root (NOT from cwd)
        base_data_dir = os.path.join(self.project_root, mode_config["data_dir"])
        
        self.paths = SimpleNamespace(
            raw_dir        = os.path.join(base_data_dir, "raw"),
            processed_dir  = os.path.join(base_data_dir, "processed"),
            reference_dir  = os.path.join(base_data_dir, "reference"),
            artifacts_dir  = os.path.join(self.project_root, self._raw_config["paths"]["artifacts_dir"])
        )

        os.makedirs(self.paths.processed_dir, exist_ok=True)
        os.makedirs(self.paths.artifacts_dir, exist_ok=True)
        
        self.excel_settings = self._raw_config.get("excel_processing", {})
        self.ocr_settings   = self._raw_config.get("ocr", {})
        self.llm_settings   = self._raw_config.get("llm", {})

    def get_excel_path(self):
        return os.path.join(self.paths.raw_dir, "excel", self.excel_settings["data_file"])