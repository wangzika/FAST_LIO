import numpy as np

def check_jumps():
    try:
        data = np.loadtxt('mat_out.txt')
    except Exception as e:
        print("Error loading mat_out.txt:", e)
        return
    
    time = data[:, 0]
    pos = data[:, 4:7] # Col 4, 5, 6 are X, Y, Z
    
    diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    
    print(f"Total points: {len(time)}")
    print(f"Time range: {time[0]:.2f}s to {time[-1]:.2f}s")
    print(f"Position X range: {np.min(pos[:, 0]):.2f}m to {np.max(pos[:, 0]):.2f}m")
    print(f"Position Y range: {np.min(pos[:, 1]):.2f}m to {np.max(pos[:, 1]):.2f}m")
    print(f"Position Z range: {np.min(pos[:, 2]):.2f}m to {np.max(pos[:, 2]):.2f}m")
    print(f"Max consecutive distance: {np.max(diffs):.4f}m")
    print(f"Mean consecutive distance: {np.mean(diffs):.4f}m")
    print(f"Std dev of consecutive distance: {np.std(diffs):.4f}m")
    
    # Let's count jumps at lower thresholds
    for thresh in [0.1, 0.2, 0.3, 0.5]:
        jump_indices = np.where(diffs > thresh)[0]
        print(f"Jumps > {thresh}m found: {len(jump_indices)}")

if __name__ == '__main__':
    check_jumps()
