"""
Extracts 10 rolling statistical features from a window of microstructure data.
Used by both the M4 Training and M8 LightGBM modules.
"""
import numpy as np

def extract(window: list[dict]):
    # We need exactly 20 events to calculate the 20-period moving averages
    if len(window) < 20:
        return None
    
    # Extract raw arrays
    vpin   = [float(r['vpin']) for r in window]
    imb    = [float(r['imbalance']) for r in window]
    spread = [float(r['spread_bps_norm']) for r in window]
    spoof  = [float(r['spoofing_score']) for r in window]
    toxic  = [1.0 if r['vpin_is_toxic'] else 0.0 for r in window]

    # Time slices (Last 5 events = short term, Last 20 = long term)
    vpin_5 = vpin[-5:]
    imb_5  = imb[-5:]
    
    # 10 Engineered Features for LightGBM
    features = [
        np.mean(vpin_5),                               # 0: mean_vpin_5
        np.mean(vpin),                                 # 1: mean_vpin_20
        np.std(vpin),                                  # 2: std_vpin_20
        np.mean(imb_5),                                # 3: mean_imb_5
        np.std(imb),                                   # 4: std_imb_20
        np.mean(imb_5) - np.mean(imb[-10:-5]),         # 5: imb_momentum
        np.mean(spread[-5:]),                          # 6: mean_spread_5
        np.mean(spoof[-5:]),                           # 7: mean_spoof_5
        np.mean(vpin_5) - np.mean(vpin[-10:-5]),       # 8: vpin_momentum
        np.mean(toxic)                                 # 9: mean_vpin_toxic_20
    ]
    
    return features