import os

def get_dir(full_path):
    full_path_list = full_path.split('/')
    full_path_folder_list = full_path_list[0:len(full_path_list)-1]
    full_path_folder = '/'.join(full_path_folder_list)

    return full_path_folder

def make_dir_if_not_exist(filepath):
    folder = get_dir(filepath)
    if not os.path.exists(folder):
        os.makedirs(folder)

def clear_temp_folder(folder):
    for filename in os.listdir(folder):
        file = f"{folder}/{filename}"
        if os.path.isfile(file):
            os.remove(file)