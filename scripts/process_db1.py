from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import argparse
import os
from scipy.signal import savgol_filter
from tqdm import tqdm
from nina_helper import *
from emg_hgr.process_utils import *
from emg_hgr.shared import *
from emg_hgr.train_utils import parse_subjects

print("(window length, window stride) = ", (window_len, window_stride))


def main():
    parser = argparse.ArgumentParser(description="Process NinaPro DB1 into windowed datasets.")
    parser.add_argument("--subjects", default="1-27", help="Subject range like '1-27' or list '1,2,3'")
    parser.add_argument("--db-path", default=db1_path, help="Path to DB1 folder")
    parser.add_argument("--output-dir", default=processed_db1_path, help="Output directory for processed data")
    args = parser.parse_args()

    subject_ids = parse_subjects(args.subjects)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"Processing DB1 -> {output_dir}")

    info_dict = db1_info()
    num_of_subject = len(subject_ids)

    for subject in tqdm(subject_ids, desc="Processing subjects"):
        print(f"\nProcessing subject {subject}...")

        data_dict = nina_helper.import_db1(args.db_path, subject, rest_length_cap=2)
        reps = info_dict['rep_labels']
        nb_test_reps = 3
        nb_splits = 12
        train_reps, test_reps = gen_split_rand(reps, nb_test_reps, nb_splits, base=[2, 5, 7])

        emg_data = data_dict['emg']
        emg_data = pd.DataFrame(emg_data)
        movements = data_dict['move'].flatten()

        emg_filtered = filter_data(data=emg_data, f=10, butterworth_order=4, btype='lowpass', fs=100)
        emg_notched = notch_filter(data=emg_filtered, f0=50, Q=30, fs=100)
        emg_filtered = emg_filtered.to_numpy()
        emg_filtered = savgol_filter(emg_filtered, window_length=11, polyorder=2, axis=0)
        # emg_normalised = normalise_emg(emg_filtered, data_dict['rep'], train_reps[0, :])

        x_all, y_all, r_all = get_windows(
            reps,
            window_len,
            window_stride,
            emg_filtered,
            data_dict['move'],
            data_dict['rep'],
            which_moves=desired_moves,
            get_valid_windows=True
        )

        # Ensure NumPy arrays
        x_all = np.asarray(x_all)
        y_all = np.asarray(y_all)

        # Map labels
        label_mapping = {move: idx for idx, move in enumerate(desired_moves)}
        # Apply mapping
        y_all_mapped = np.array([label_mapping[label] for label in y_all], dtype=np.int32)

        # Split train and test sets
        subject_str = f"{subject:02d}"
        train_idx = get_idxs(r_all, train_reps[0, :])
        X_train = np.squeeze(x_all[train_idx, :, :, :])
        print(f"Subject {subject_str} - X_train shape =", X_train.shape)
        y_train = y_all_mapped[train_idx].reshape(-1, 1)

        test_idx = get_idxs(r_all, test_reps[0, :])
        X_test = np.squeeze(x_all[test_idx, :, :, :])
        y_test = y_all_mapped[test_idx].reshape(-1, 1)

        print(f"Subject {subject_str} - X_train_spectrograms shape =", X_train.shape)
        print(f"Subject {subject_str} - X_test_spectrograms shape =", X_test.shape)

        np.save(os.path.join(output_dir, f"s{subject_str}_X_train.npy"), X_train)
        np.save(os.path.join(output_dir, f"s{subject_str}_X_test.npy"), X_test)
        np.save(os.path.join(output_dir, f"s{subject_str}_y_train.npy"), y_train)
        np.save(os.path.join(output_dir, f"s{subject_str}_y_test.npy"), y_test)


if __name__ == "__main__":
    main()
