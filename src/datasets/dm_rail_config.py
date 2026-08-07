import numpy as np


ID2TRAINID = np.asarray([
    11, 11, 0, 1, 1, 1, 2, 11, 11, 11, 11, 11, 11, 11, 11, 3, 11, 4, 5, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 6, 11, 11, 11, 7, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 9, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 3, 11, 3, 11, 11, 11, 11,
    11, 11, 11, 10, 11
    ])

CLASS_NAMES = ["Ground", 
               "Vegetation", 
               "Building", 
               "Pole",
               "Bridge",
               "OverheadInfra",
               "RoadPavement",
               "WhiteMarking",
               "RailTrack",
               "Fence",
               "AnciliaryStruct",
            #    "Ignored"
               ]

WINDOWS = {
    "train": ["Rail_Ashby_to_Bankhead_Rail_Ashby_to_Holmes_utm",
                "Rail_Avondale_to_Indian_Creek_utm",
                "Rail_Lenox_to_Chamblee_utm"
                ],
    "val": ["Rail_Medical_Center_to_Dunwoody_utm",],
    "test": ["Rail_Dunwoody_to_North_Point_utm",],
}

