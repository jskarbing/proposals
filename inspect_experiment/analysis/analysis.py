from .data_io import load_csv_data
from .metrics import calculate_fleiss_kappas
from .glmm import prepare_data_for_glmm, fit_bayesian_glmm, summarise_glmm_results, load_glmm_results
from .plotting import plot_glmm_input_data


def analyse_csv(csv_path):
    """Compute and print agreement metrics for a processed evaluation CSV.

    Args:
        csv_path: Path to the evaluation CSV to analyse.

    Returns:
        None
    """
    df = load_csv_data(csv_path)

    # Calculate and print Fleiss' ϰ for each LLM model
    kappas = calculate_fleiss_kappas(df)
    for model in df['model'].unique():
        print(f"Fleiss' ϰ for {model}: {kappas[model]}")

    # Prepare the data for the GLMM, and plot this input data
    save_path = "inspect_experiment/experiments/1_two_cheap_models"
    data = prepare_data_for_glmm(df, save_path)
    plot_glmm_input_data(data, save_path=save_path)

    # Fit the GLMM and summarise results
    model, idata = fit_bayesian_glmm(data, save_path=save_path)
    # idata = load_glmm_results(f"{save_path}/glmm_results.nc")
    summarise_glmm_results(None, idata, save_path)


if __name__ == '__main__':
    import sys

    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_models/run_output_data/2chm_full_run_output.csv"

    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
