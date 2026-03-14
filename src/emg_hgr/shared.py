db1_path = "data/raw/DB1"
db5_path = "data/raw/DB5"
processed_db1_path = "data/processed/DB1"
processed_db5_path = "data/processed/DB5"
outputs_models_path = "outputs/models"
outputs_logs_path = "outputs/logs"
################################## window ####################################
# DB1
# window_len = 150
# window_stride = 30

# DB5
window_len = 200
window_stride = 30
# window_len = 300
# window_stride = 50

################################## gesture ####################################
predict_class = 5

desired_moves = [17, 18, 25, 26, 43]  # 5 [noGesture, open, fist, wave in, wave out, pinch]
# desired_moves = [12, 13, 14, 17, 18, 25, 26, 34, 43]  # 9 [thumb extension, thumb up, Y extension, open, fist, wave in, wave out, wrap, pinch]
# desired_moves = [12, 13, 14, 17, 18, 25, 26, 34, 39, 43]  # 10 [thumb extension, thumb up, Y extension, open, fist, wave in, wave out, wrap, sphere grasp, pinch]
# desired_moves = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 25, 26, 34, 43]

################################## class ####################################
class_names = ['open', 'fist', 'wave in', 'wave out', 'pinch']
# class_names = ['thumb extension', 'thumb up', 'Y extension', 'open', 'fist', 'wave in', 'wave out', 'wrap', 'pinch']
# class_names = ['thumb extension', 'thumb up', 'Y extension', 'open', 'fist', 'wave in', 'wave out', 'wrap', 'sphere grasp', 'pinch']
# class_names = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', 'thumb extension', 'thumb up', 'Y extension', 'open', 'fist', 'wave in', 'wave out', 'wrap', 'pinch']

################################## shape ####################################
# DB1
EMG_shape = (150, 10)
# DB5
# EMG_shape = (200, 16)
