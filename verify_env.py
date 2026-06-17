from locals import LLM_MODEL
import sys

def check_virtual_environment():
    """Check if virtual environment is active"""
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        return True
    else:
        return False
    
def check_missing_packages():
    packages_to_check = [
        ('openai', 'OpenAI SDK'),
        ('transformers', 'Sentence Transformer to generate embeddings')
    ]

    missing_packages = []

    for package, description in packages_to_check:
        try:
            __import__(package)
        except ImportError:
            print(f"{description} Missing")
            missing_packages.append(package)

    return len(missing_packages) > 0 


def main():

    checks = {
        'Virtual Environemnt': check_virtual_environment(),
        'Check Packages': not check_missing_packages()
    }
    print("="*60)
    for k, v in checks.items():
        print(f"{k}: {v and "PASS" or "FAILED"}")
    print("="*60)


if __name__ == '__main__':
    main()