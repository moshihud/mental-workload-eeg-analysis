"""
This script performs the following tasks:
1. Loads EEG data from a MATLAB file ('WLDataCW.mat') and preprocesses it.
2. Splits each trial into segments and computes the average power in five EEG frequency bands
   (Delta, Theta, Alpha, Beta, Gamma) using Welch's method.
3. Builds a feature matrix for each trial, where each trial is represented by a feature vector.
4. Performs feature selection using ANOVA F-test (SelectKBest) to reduce the number of features.
5. Implements logistic regression from scratch.
6. Evaluates the logistic regression model using 5-fold cross-validation with multiple learning rates.
"""
import scipy.io
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from numpy.fft import fft
from scipy.signal import welch

# Load the MATLAB file
mat = scipy.io.loadmat('WLDataCW.mat')
data = mat['data']
labels = mat['label']

# Transpose the data so that each trial is the first axis.
data = np.transpose(data, (2, 0, 1))
# Flatten labels to shape (360,)
labels = labels.flatten()

print("Data shape (trials, channels, samples):", data.shape)
print("Labels shape:", labels.shape)

# Define the frequency bands to extract power from.
freq_bands = {
    'delta': (0.5, 4),   # Delta band: 0.5 - 4 Hz
    'theta': (4, 8),     # Theta band: 4 - 8 Hz
    'alpha': (8, 13),    # Alpha band: 8 - 13 Hz
    'beta':  (13, 30),   # Beta band: 13 - 30 Hz
    'gamma': (30, 45)    # Gamma band: 30 - 45 Hz
}

# Set sampling rate and segment parameters.
# Here assume each trial is 4 seconds long with 512 samples, so the sampling rate is:
fs = 128                    # Sampling frequency in Hz (128 Hz)
segment_length = 2          # Each segment length in seconds
samples_per_segment = fs * segment_length  # 256 samples per segment

def split_into_segments(trial_data, fs, segment_length=2):
    """
    Splits a trial's data into consecutive segments of fixed length.
    
    Parameters:
      trial_data : np.array
          EEG data for one trial of shape (n_channels, n_samples).
      fs : int
          Sampling frequency.
      segment_length : int, optional
          Length of each segment in seconds.
          
    Returns:
      segments : list of np.array
          List of segments, each with shape (n_channels, segment_samples).
    """
    n_channels, n_samples = trial_data.shape
    seg_samples = fs * segment_length
    segments = []
    start = 0
    while start + seg_samples <= n_samples:
        segment = trial_data[:, start:start+seg_samples]
        segments.append(segment)
        start += seg_samples
    return segments

def compute_band_powers(eeg_data, fs, freq_bands):
    """
    Computes the average power in each specified frequency band for each channel.
    Uses Welch's method to estimate the power spectral density (PSD).
    
    Parameters:
      eeg_data : np.array
          EEG data of shape (n_channels, n_samples) for one segment.
      fs : int
          Sampling frequency.
      freq_bands : dict
          Dictionary with frequency band names as keys and (fmin, fmax) tuples as values.
          
    Returns:
      feature_vector : np.array
          1D feature vector that concatenates the average power for each band across channels.
          Final length is (n_channels * number_of_bands).
    """
    # Use Welch's method to compute the power spectral density (PSD)
    freqs, psd = welch(eeg_data, fs=fs, nperseg=fs * segment_length)
    
    band_powers = []
    for band, (fmin, fmax) in freq_bands.items():
        # Identify frequency indices within the current band
        idx_band = np.where((freqs >= fmin) & (freqs <= fmax))[0]
        # Compute average power for each channel within this frequency band
        avg_power = np.mean(psd[:, idx_band], axis=1)  # shape: (n_channels,)
        band_powers.append(avg_power)
    
    # Concatenate the band powers for all bands into a single vector.
    # For n_channels = 62 and 5 bands, the output length will be 62 * 5 = 310.
    return np.concatenate(band_powers, axis=0)

all_features = []
all_labels = []

# Loop over each trial in the data
for i in range(data.shape[0]):
    trial_data = data[i]  # trial_data shape: (n_channels, n_samples)
    
    # Split the trial into segments (each segment is 2 seconds long)
    segments = split_into_segments(trial_data, fs=fs, segment_length=segment_length)
    
    # Compute features for each segment and then average across segments for the trial
    segment_features = []
    for seg in segments:
        seg_feat = compute_band_powers(seg, fs, freq_bands)
        segment_features.append(seg_feat)
    
    if segment_features:
        # Average features across segments to get one feature vector per trial
        trial_features = np.mean(segment_features, axis=0)
    else:
        # If no segments were produced (edge case), use a zero vector
        trial_features = np.zeros(len(freq_bands) * trial_data.shape[0])
    
    all_features.append(trial_features)
    all_labels.append(labels[i])

# Convert lists to NumPy arrays
X = np.array(all_features)  # Feature matrix of shape (n_trials, n_features) e.g., (360, 310)
y = np.array(all_labels)

print("Feature matrix shape:", X.shape)  # Expected: (360, 310)

# For example, select the top 50 features based on ANOVA F-test.
selector = SelectKBest(score_func=f_classif, k=50)
X_selected = selector.fit_transform(X, y)
print("Reduced feature matrix shape after feature selection:", X_selected.shape)

def sigmoid(z):
    """Computes the sigmoid activation."""
    return 1 / (1 + np.exp(-z))

def initialize_weights(n_features):
    """
    Initializes weights and bias to zeros.
    
    Parameters:
      n_features : int
          Number of features.
          
    Returns:
      W : np.array
          Weight vector of shape (n_features, 1).
      b : float
          Bias term.
    """
    W = np.zeros((n_features, 1))
    b = 0
    return W, b

def forward_propagation(X, W, b):
    """
    Performs forward propagation.
    
    Parameters:
      X : np.array
          Input data of shape (n_features, m) where m is the number of samples.
      W : np.array
          Weight vector.
      b : float
          Bias term.
          
    Returns:
      A : np.array
          Activation (predicted probabilities) of shape (1, m).
    """
    Z = np.dot(W.T, X) + b  # Linear combination, shape (1, m)
    A = sigmoid(Z)         # Sigmoid activation
    return A

def compute_loss(A, Y):
    """
    Computes the binary cross-entropy loss.
    Usig Binary Cross-Entropy (with log) because this is the standard method for binary classification tasks
    Not using Mean Squared Error (MSE) because it doesn't perform well for classification.
    
    Parameters:
      A : np.array
          Predicted probabilities (1, m).
      Y : np.array
          True labels (1, m).
          
    Returns:
      loss : float
          Computed loss.
    """
    m = Y.shape[1]
    epsilon = 1e-8  # Small constant to avoid log(0)
    loss = -np.mean(Y * np.log(A + epsilon) + (1 - Y) * np.log(1 - A + epsilon)) # Binary Cross-Entropy with log
    return loss

def backward_propagation(X, A, Y):
    """
    Performs backward propagation to compute gradients.
    
    Parameters:
      X : np.array
          Input data of shape (n_features, m).
      A : np.array
          Activation from forward propagation (1, m).
      Y : np.array
          True labels (1, m).
          
    Returns:
      dW : np.array
          Gradient of the loss with respect to weights.
      db : float
          Gradient of the loss with respect to bias.
    """
    m = X.shape[1]
    dZ = A - Y  # Difference between predictions and true labels
    dW = np.dot(X, dZ.T) / m
    db = np.sum(dZ) / m
    return dW, db

def update_weights(W, b, dW, db, learning_rate):
    """
    Updates weights and bias using gradient descent.
    
    Parameters:
      W, b : current weights and bias.
      dW, db : gradients.
      learning_rate : float
          Learning rate for gradient descent.
          
    Returns:
      W, b : updated weights and bias.
    """
    W -= learning_rate * dW
    b -= learning_rate * db
    return W, b

def predict_labels(probabilities, threshold=0.5):
    """
    Predicts binary labels based on probabilities and a threshold.
    
    Parameters:
      probabilities : np.array
          Predicted probabilities (1, m).
      threshold : float, optional
          Classification threshold (default is 0.5).
          
    Returns:
      np.array of int:
          Predicted labels (0 or 1).
    """
    return (probabilities >= threshold).astype(int)

def compute_accuracy(Y_pred, Y_test):
    """
    Computes the classification accuracy.
    
    Parameters:
      Y_pred : np.array
          Predicted labels.
      Y_test : np.array
          True labels.
          
    Returns:
      float: Accuracy as a percentage.
    """
    return np.mean(Y_pred == Y_test) * 100

def logistic_regression(X, Y, learning_rate, num_iterations=3000, threshold=0.0001):
    """
    Trains a logistic regression model using gradient descent with adjustable parameters.

    Parameters:
      X : np.array of shape (n_features, m)
          Input features, where m is the number of samples.
      Y : np.array of shape (1, m)
          True binary labels.
      learning_rate : float
          Learning rate for gradient descent.
      num_iterations : int, optional
          Maximum number of iterations (default is 3000).
      threshold : float, optional
          Loss threshold for early stopping (default is 0.0001).

    Returns:
      W : np.array of shape (n_features, 1)
          Trained weight vector.
      b : float
          Trained bias.
    """
    W, b = initialize_weights(X.shape[0])
    
    for i in range(num_iterations):
        A = forward_propagation(X, W, b)
        loss = compute_loss(A, Y)
        dW, db = backward_propagation(X, A, Y)
        W, b = update_weights(W, b, dW, db, learning_rate)
        
        # Early stopping if the loss is below the specified threshold
        if loss <= threshold:
            print(f"Early stopping at iteration {i} with loss {loss:.6f}")
            break
            
    return W, b

def evaluate_logistic_model(X, Y, learning_rate):
    """
    Evaluates the scratch-built logistic regression model using 5-fold cross-validation.
    
    Parameters:
      X : np.array of shape (num_samples, num_features)
          The feature matrix (e.g., reduced features, e.g., (360, 310) or after feature selection).
      Y : np.array of shape (num_samples,)
          Binary labels (0 or 1) for each sample.
      learning_rate : float
          Learning rate for the logistic regression training.
          
    Returns:
      accuracies : list of float
          Accuracy for each fold.
      final_accuracy : float
          Average accuracy across all folds.
    """
    num_samples = X.shape[0]  # e.g., 360 samples
    set_size = num_samples // 5  # 72 samples per fold
    accuracies = []

    # Split data sequentially into 5 folds
    for fold in range(5):
        # Define test indices for the current fold (sequential block)
        test_idx = np.arange(fold * set_size, (fold + 1) * set_size)
        # Remaining indices are used for training
        train_idx = np.setdiff1d(np.arange(num_samples), test_idx)

        # Prepare training and testing sets
        # Scratch model expects data with shape (n_features, m)
        X_train = X[train_idx].T  # Shape: (num_features, number of training samples)
        X_test  = X[test_idx].T   # Shape: (num_features, number of test samples)
        Y_train = Y[train_idx].reshape(1, -1).astype(np.float64)  # Shape: (1, number of training samples)
        Y_test  = Y[test_idx].reshape(1, -1).astype(np.float64)   # Shape: (1, number of test samples)

        # Train logistic regression model using our scratch implementation
        W, b = logistic_regression(X_train, Y_train, learning_rate=learning_rate)
        
        # Obtain predictions on the test set
        A_test = forward_propagation(X_test, W, b)
        Y_pred = predict_labels(A_test)
        
        # Compute accuracy for the fold
        accuracy = compute_accuracy(Y_pred, Y_test)
        accuracies.append(accuracy)
        print(f"Fold {fold + 1} Accuracy: {accuracy:.2f}%")
    
    final_accuracy = np.mean(accuracies)
    print(f"\nFinal 5-Fold CV Accuracy: {final_accuracy:.2f}%")
    return accuracies, final_accuracy

print("\nEvaluating model with learning_rate = 0.001")
accuracies, avg_acc = evaluate_logistic_model(X_selected, labels, learning_rate=0.001)

print("\nEvaluating model with learning_rate = 0.005")
accuracies, avg_acc = evaluate_logistic_model(X_selected, labels, learning_rate=0.005)

print("\nEvaluating model with learning_rate = 0.01")
accuracies, avg_acc = evaluate_logistic_model(X_selected, labels, learning_rate=0.01)

print("\nEvaluating model with learning_rate = 0.05")
accuracies, avg_acc = evaluate_logistic_model(X_selected, labels, learning_rate=0.05)

print("\nEvaluating model with learning_rate = 0.25")
accuracies, avg_acc = evaluate_logistic_model(X_selected, labels, learning_rate=0.25)
