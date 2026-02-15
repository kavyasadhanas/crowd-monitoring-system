from collections import deque

history = deque(maxlen=30)

def predict_crowd(count):

    history.append(count)

    if len(history) < 5:
        return "Calculating..."

    # trend slope
    trend = history[-1] - history[0]

    # prediction logic
    if trend > 5:
        return "Rapid Increase"
    elif trend > 2:
        return "Increasing"
    elif trend < -5:
        return "Rapid Decrease"
    elif trend < -2:
        return "Decreasing"
    else:
        return "Stable"
