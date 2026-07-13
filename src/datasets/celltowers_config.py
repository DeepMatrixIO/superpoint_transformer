import numpy as np


# Maps raw LAS `classification` codes to train IDs. Indexed by the raw
# code, the value is the train ID. The "noise" class (raw code 0) is sent
# to the void/ignored index (`num_classes` == 4), so it is excluded from
# the loss and the metrics. Requires `remap=True` when reading clouds.
#   raw 0 (noise)          -> 4  (void / ignored)
#   raw 1 (tower building) -> 0
#   raw 2 (panel antenna)  -> 1
#   raw 3 (microwave dish) -> 2
#   raw 4 (RRU)            -> 3
# NB: this assumes raw codes are in [0, 4]. If the LAS files contain codes
# >= 5, extend this table (mapping any extra code to 4 to ignore it).
ID2TRAINID = np.asarray([4, 0, 1, 2, 3])

CLASS_NAMES = ["tower building",
                "panel antenna",
                "microwave dish",
                "RRU",
                # "noise" is ignored (raw code 0 -> void index num_classes)
               ]

WINDOWS = {
    "train": ["bbox_repaired1769163805536",
              "bbox_repaired1769509910169",
              "bbox_repaired1772456495408",

              "bbox_repaired1769509960844",
              "bbox_repaired1779870772213",
              "bbox_repaired1769500472915",
              "bbox_repaired1769510124553",

              "bbox_repaired1769503558835",
              "bbox_repaired1770623481525",
              "bbox_repaired1780114421062",
              "bbox_repaired1769505878298",
              "bbox_repaired1770623968453",
                ],
    "val": ["bbox_repaired1780114205706",
            "bbox_repaired1769492953560",
            ],
    "test": ["bbox_repaired1780114205706",
            "bbox_repaired1769492953560",
            ],
}