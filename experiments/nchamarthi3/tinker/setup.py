#!/usr/bin/env python3

import os


def check_api_key():
    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY not set. export TINKER_API_KEY=<your_key>")
    return api_key


def initialize_service_client():
    check_api_key()
    import sys
    import importlib
    from pathlib import Path
    
    local_tinker = sys.modules.get('tinker')
    if local_tinker is not None and not hasattr(local_tinker, 'ServiceClient'):
        del sys.modules['tinker']
        if 'tinker.setup' in sys.modules:
            del sys.modules['tinker.setup']
        if 'tinker.data_formatter' in sys.modules:
            del sys.modules['tinker.data_formatter']
    
    tinker_pkg_path = Path(__file__).parent.parent / "runs" / "gpt-oss-20b" / "venv" / "lib" / "python3.13" / "site-packages"
    if tinker_pkg_path.exists() and str(tinker_pkg_path) not in sys.path:
        sys.path.insert(0, str(tinker_pkg_path))
    
    try:
        tinker = importlib.import_module('tinker')
        if not hasattr(tinker, 'ServiceClient'):
            raise ImportError("Installed tinker package does not have ServiceClient")
    except ImportError:
        raise RuntimeError("Could not import installed tinker package. Make sure it's installed: pip install tinker")
    
    try:
        service_client = tinker.ServiceClient()
        return service_client
    except Exception as e:
        raise RuntimeError(f"Failed to init Tinker client: {e}")


def list_available_models(service_client):
    try:
        capabilities = service_client.get_server_capabilities()
        models = capabilities.supported_models
        
        model_names = []
        for model in models:
            model_names.append(model.model_name)
        
        return model_names
    except Exception as e:
        raise RuntimeError(f"Failed to list models: {e}")


def find_model_variants(model_names, target_model, variants=None):
    if target_model in model_names:
        return target_model, True
    
    if variants:
        for variant in variants:
            for model_name in model_names:
                if variant.lower() in model_name.lower():
                    return model_name, False
    
    target_lower = target_model.lower()
    for model_name in model_names:
        if target_lower in model_name.lower():
            return model_name, False
    
    return None, False


def get_recommended_model(service_client, preferred_model=None):
    model_names = list_available_models(service_client)
    
    if not model_names:
        raise RuntimeError("No models available")
    
    if preferred_model:
        found_model, is_exact = find_model_variants(model_names, preferred_model)
        if found_model:
            return found_model
    
    return model_names[0]


def test_model_loading(service_client, model_name, rank=32):
    try:
        training_client = service_client.create_lora_training_client(
            base_model=model_name,
            rank=rank
        )
        return training_client
    except Exception as e:
        raise RuntimeError(f"Failed to create training client: {e}")


def main(preferred_model=None):
    service_client = initialize_service_client()
    recommended_model = get_recommended_model(service_client, preferred_model=preferred_model)
    
    try:
        test_client = test_model_loading(service_client, recommended_model, rank=32)
        return service_client, recommended_model
    except Exception as e:
        raise


if __name__ == "__main__":
    import sys
    preferred = sys.argv[1] if len(sys.argv) > 1 else None
    service_client, model_name = main(preferred_model=preferred)
