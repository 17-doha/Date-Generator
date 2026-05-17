import argparse
import sys
import os

# Ensure the model directory is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from model_evaluation import generate_predictions

def main():
    parser = argparse.ArgumentParser(description="Generate predictions from date models")
    parser.add_argument("-i", "--input", required=True, help="Path to input text file")
    parser.add_argument("-o", "--output", required=True, help="Path to output text file")
    parser.add_argument("-m", "--model", default="diffusion", 
                        choices=["date_predictor", "cgan", "cvae", "diffusion"],
                        help="Model to use for prediction (default: diffusion)")
    
    args = parser.parse_args()
    
    try:
        generate_predictions(
            model_name=args.model,
            input_file_path=args.input,
            output_file_path=args.output
        )
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
