from utils import clean_log_folders, find_log_folders
from datetime import datetime

folders = find_log_folders(
    log_root='D:\\WORK\\Severstal\\MAIN_REP\\logs',

    min_epochs=18,
    after_date='20261101'
)
print(folders)
