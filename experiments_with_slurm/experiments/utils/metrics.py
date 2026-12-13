import numpy as np


def outputs_to_probabilities(outputs):
    """Return class probabilities for a (n_samples, n_classes) array.

    Rows that are already probabilities (non-negative, sum to 1) are
    returned unchanged. Any other array is treated as logits and passed
    through softmax.
    """
    from scipy.special import softmax

    outputs = np.asarray(outputs, dtype=np.float64)
    if np.all(outputs >= 0) and np.allclose(outputs.sum(axis=1), 1.0, atol=1e-4):
        return outputs
    return softmax(outputs, axis=1)


def compute_metrics_from_outputs(targets, outputs):
    """Compute the metrics for estimator outputs that may be logits.

    Estimators trained with a criterion other than CrossEntropyLoss
    return the raw module output from skorch's predict_proba, which is
    logits for some estimators and probabilities for others.
    """
    return compute_metrics(targets, outputs_to_probabilities(outputs))


def compute_metrics(targets, probabilities):
    from dlordinal.metrics import (
        accuracy_off1,
        amae,
        gmes,
        mes,
        minimum_sensitivity,
        mmae,
        ranked_probability_score,
    )
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        mean_absolute_error,
        recall_score,
    )

    targets = np.array(targets)
    probabilities = np.array(probabilities)

    if len(probabilities.shape) > 1:
        predictions = np.argmax(probabilities, axis=1)
    else:
        predictions = np.array(probabilities)

    metrics = {
        "QWK": cohen_kappa_score(targets, predictions, weights="quadratic"),
        "MAE": mean_absolute_error(targets, predictions),
        "1-off": accuracy_off1(targets, predictions),
        "CCR": accuracy_score(targets, predictions),
        "MS": minimum_sensitivity(targets, predictions),
        "BalancedAccuracy": balanced_accuracy_score(targets, predictions),
        "AMAE": amae(targets, predictions),
        "MMAE": mmae(targets, predictions),
        "RPS": ranked_probability_score(targets, probabilities),
        "MES": mes(targets, predictions),
        "GMES": gmes(targets, predictions),
    }

    # Compute sensitivities for each class
    sensitivities = np.array(recall_score(targets, predictions, average=None))

    for i, sens in enumerate(sensitivities):
        metrics[f"Sens{i}"] = sens

    return metrics
