"""估计当前录音低能量分位的背景水平。"""

def estimate(observations, baseline):
    if not observations:
        return baseline
    energies = sorted(obs.energy for obs in observations)
    low = energies[len(energies) // 5]
    return max(baseline, min(baseline * 3, low * 1.8))
