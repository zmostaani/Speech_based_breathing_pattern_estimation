from bob.extension import rc

root_dir = rc["ComParE2020_UCL-SBM"]
task_name = "ComParE2020_Breathing"
feature_set = "ComParE"
team_name = "ComParE_2020"
submission_index = 1


TFRECORDS_EXT = ".tfrecords"


TRAIN_PHILIPS = [
    "00_Para_Audio.wav",
    "01_Para_Audio.wav",
    "02_Para_Audio.wav",
    "03_Para_Audio.wav",
    "04_Para_Audio.wav",
    "05_Para_Audio.wav",
    "06_Para_Audio.wav",
    "07_Para_Audio.wav",
    "08_Para_Audio.wav",
    "09_Para_Audio.wav",
    "10_Para_Audio.wav",
    "11_Para_Audio.wav",
    "12_Para_Audio.wav",
    "13_Para_Audio.wav",
    "14_Para_Audio.wav",
    "15_Para_Audio.wav",
    "16_Para_Audio.wav",
    "17_Para_Audio.wav",
    "18_Para_Audio.wav",
    "19_Para_Audio.wav",
    "20_Para_Audio.wav",
    "21_Para_Audio.wav",
    "22_Para_Audio.wav",
    "23_Para_Audio.wav",
    "24_Para_Audio.wav",
    "25_Para_Audio.wav",
    "26_Para_Audio.wav",
    "27_Para_Audio.wav",
    "28_Para_Audio.wav",
]
DEVEL_PHILIPS = ["29_Para_Audio.wav", "30_Para_Audio.wav", "31_Para_Audio.wav"]
TEST_PHILIPS = [
    "32_Para_Audio.wav",
    "33_Para_Audio.wav",
    "34_Para_Audio.wav",
    "35_Para_Audio.wav",
    "36_Para_Audio.wav",
    "37_Para_Audio.wav",
    "38_Para_Audio.wav",
    "39_Para_Audio.wav",
]

FILELIST_PHILIPS = {"train": TRAIN_PHILIPS, "devel": DEVEL_PHILIPS, "test": TEST_PHILIPS, "all": TRAIN_PHILIPS+DEVEL_PHILIPS+TEST_PHILIPS}


TRAIN_PHILIPS_SMALL = [
    "00_Para_Audio.wav",
    "01_Para_Audio.wav",
    "02_Para_Audio.wav",
    "03_Para_Audio.wav",
    "04_Para_Audio.wav",
    "05_Para_Audio.wav",
    "06_Para_Audio.wav",
    "07_Para_Audio.wav",
    "08_Para_Audio.wav",
    "09_Para_Audio.wav",
]
DEVEL_PHILIPS_SMALL = ["29_Para_Audio.wav",]
TEST_PHILIPS_SMALL = [
    "32_Para_Audio.wav",
    "33_Para_Audio.wav",
    "34_Para_Audio.wav",
]

FILELIST_PHILIPS_SMALL = {"train": TRAIN_PHILIPS_SMALL, "devel": DEVEL_PHILIPS_SMALL, "test": TEST_PHILIPS_SMALL, "all": TRAIN_PHILIPS_SMALL+DEVEL_PHILIPS_SMALL+TEST_PHILIPS_SMALL}



TRAIN_UCL = [
    "train_00.wav",
    "train_01.wav",
    "train_02.wav",
    "train_03.wav",
    "train_04.wav",
    "train_05.wav",
    "train_06.wav",
    "train_07.wav",
    "train_08.wav",
    "train_09.wav",
    "train_10.wav",
    "train_11.wav",
    "train_12.wav",
    "train_13.wav",
    "train_14.wav",
]
DEVEL_UCL = ["train_15.wav", "train_16.wav"]
TEST_UCL = [
    "devel_00.wav",
    "devel_01.wav",
    "devel_02.wav",
    "devel_03.wav",
    "devel_04.wav",
    "devel_05.wav",
    "devel_06.wav",
    "devel_07.wav",
    "devel_08.wav",
    "devel_09.wav",
    "devel_10.wav",
    "devel_11.wav",
    "devel_12.wav",
    "devel_13.wav",
    "devel_14.wav",
    "devel_15.wav",
]

FILELIST_UCL = {"train": TRAIN_UCL, "devel": DEVEL_UCL, "test": TEST_UCL, "all": TRAIN_UCL+DEVEL_UCL+TEST_UCL}


TRAIN_ALL_UCL = [
    "train_00.wav",
    "train_01.wav",
    "train_02.wav",
    "train_03.wav",
    "train_04.wav",
    "train_05.wav",
    "train_06.wav",
    "train_07.wav",
    "train_08.wav",
    "train_09.wav",
    "train_10.wav",
    "train_11.wav",
    "train_12.wav",
    "train_13.wav",
    "train_14.wav",
    "devel_00.wav",
    "devel_01.wav",
    "devel_02.wav",
    "devel_03.wav",
    "devel_04.wav",
    "devel_05.wav",
    "devel_06.wav",
    "devel_07.wav",
    "devel_08.wav",
    "devel_09.wav",
    "devel_10.wav",
    "devel_11.wav",
    "devel_12.wav",
    "devel_13.wav",
]
DEVEL_ALL_UCL = [
    "train_15.wav",
    "train_16.wav",
    "devel_14.wav",
    "devel_15.wav",
]

TEST_ALL_UCL = [
    "test_00.wav",
    "test_01.wav",
    "test_02.wav",
    "test_03.wav",
    "test_04.wav",
    "test_05.wav",
    "test_06.wav",
    "test_07.wav",
    "test_08.wav",
    "test_09.wav",
    "test_10.wav",
    "test_11.wav",
    "test_12.wav",
    "test_13.wav",
    "test_14.wav",
    "test_15.wav",
]

FILELIST_ALL_UCL = {"train": TRAIN_ALL_UCL, "devel": DEVEL_ALL_UCL, "test": TEST_ALL_UCL}
