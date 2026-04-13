import sys
import pickle

print("Starting checks...", file=sys.stderr)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

if hasattr(scaler, 'feature_names_in_'):
    print("Scaler Features:", list(scaler.feature_names_in_))
if hasattr(scaler, 'n_features_in_'):
    print("Scaler n_features_in_:", scaler.n_features_in_)

with open('ridge.pkl', 'rb') as f:
    model = pickle.load(f)

if hasattr(model, 'feature_names_in_'):
    print("Model Features:", list(model.feature_names_in_))
if hasattr(model, 'n_features_in_'):
    print("Model n_features_in_:", model.n_features_in_)

print("Checks complete.", file=sys.stderr)
