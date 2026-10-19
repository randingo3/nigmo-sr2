"""Training Launcher (Tk GUI): build training command lines for local runs or Colab."""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)

from nigmo_sr.apps.train_launcher.app import main

if __name__ == "__main__":
    main()
