"""
Heuristic rules to bootstrap the first LightGBM model. 
Once M8 is live, it will learn to find these regimes on its own, but it needs 
a starting point to map math to human labels.
"""

def label(features: list) -> str:
    # Unpack the features for readability
    mean_vpin_20       = features[1]
    mean_imb_5         = features[3]
    mean_spread_5      = features[6]
    mean_vpin_toxic_20 = features[9]

    # Rule 1: Crisis (Toxicity is high and spreads are blowing out)
    if mean_vpin_toxic_20 > 0.4 or mean_spread_5 > 2.0:
        return "crisis"
        
    # Rule 2: Trending (High directional imbalance + elevated informed trading)
    elif abs(mean_imb_5) > 0.65 and mean_vpin_20 > 0.6:
        return "trending"
        
    # Rule 3: Mean Reverting (Everything is calm, low toxicity, normal spread)
    else:
        return "mean_reverting"