import argparse
import glob
import pandas as pd
from utils import compute_metrics_from_csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute REDD accuracy, R2 score, and MAE for prediction and real value CSV files.")
    parser.add_argument('--results_dir', type=str, default="results", help='Directory to save metrics results (optional)')
    args = parser.parse_args()

    results_dir = args.results_dir
    # Find all prediction/real value pairs for houses
    pred_files = glob.glob(f"{results_dir}/prediction_transformer_house*.csv")
    real_files = glob.glob(f"{results_dir}/real_values_transformer_house*.csv")
    print(f"Found prediction files: {pred_files}")
    print(f"Found real value files: {real_files}")
    # Map house number to file
    pred_map = {f.split("house")[-1].split(".")[0]: f for f in pred_files}
    real_map = {f.split("house")[-1].split(".")[0]: f for f in real_files}
    print(f"Prediction map: {pred_map}")
    print(f"Real value map: {real_map}")
    # Collect metrics for each house
    rows = []
    for house_num in pred_map:
        if house_num in real_map:
            print(f"Processing house {house_num}")
            metrics = compute_metrics_from_csv(pred_map[house_num], real_map[house_num])
            print(f"Metrics for house {house_num}: {metrics}")
            # Add metrics for each appliance
            house_metrics = []
            for appliance, vals in metrics.items():
                redd = vals['redd_accuracy']
                r2 = vals['r2_score']
                mae = vals['mae']
                if redd < 0 or r2 < 0:
                    rows.append([house_num, appliance, 'LA', 'LA', mae])
                else:
                    rows.append([house_num, appliance, redd, r2, mae])
                house_metrics.append(vals)
            # Add total row (mean of all appliances)
            if house_metrics:
                total_redd = sum([m['redd_accuracy'] for m in house_metrics]) / len(house_metrics)
                total_r2 = sum([m['r2_score'] for m in house_metrics]) / len(house_metrics)
                total_mae = sum([m['mae'] for m in house_metrics]) / len(house_metrics)
                if total_redd < 0 or total_r2 < 0:
                    rows.append([house_num, 'Total', 'LA', 'LA', total_mae])
                else:
                    rows.append([house_num, 'Total', total_redd, total_r2, total_mae])
    # Create DataFrame and save as CSV for Google Docs
    df = pd.DataFrame(rows, columns=["House #", "Appliance", "REDD Accuracy", "R2 Score", "MAE"])
    print(df)
    df.to_csv(f"{results_dir}/metrics_summary.csv", index=False)
    print(f"Summary table saved to {results_dir}/metrics_summary.csv")
