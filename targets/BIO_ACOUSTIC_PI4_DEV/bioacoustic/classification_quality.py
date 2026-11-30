"""Lọc nhãn thận trọng khi điểm lớp YOLO không rõ ràng.

Cách này có thể chặn một số nhận diện nhầm động vật nhưng KHÔNG THỂ sửa dự đoán sai có độ tin cậy cao
(ví dụ: ba lô bị nhận nhầm là chó với điểm 0,95).
"""

ANIMAL_CLASSES={'dog','cat','bird','horse','sheep','cow','bear','elephant'}


def cautious_label(label, best_score, second_score, *, animal_threshold=.80,
                   animal_margin=.20, general_margin=.10):
    """Trả về (nhãn_hiển_thị, đáng_tin_cậy). Không giả định có mô hình mới."""
    best=float(best_score); second=float(second_score)
    if not (0<=second<=best<=1):
        raise ValueError('Điểm phân loại không hợp lệ.')
    margin=best-second
    if margin<general_margin or (label in ANIMAL_CLASSES and
                                (best<animal_threshold or margin<animal_margin)):
        return 'unidentified object',False
    return label,True
