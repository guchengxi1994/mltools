def zoom_xml(src, zoom_factor, x_min, y_min, x_max, y_max):
    """
    根据缩放因子计算缩放后XML标注框的坐标

    参数:
        src: 原始图像数组，用于获取图像尺寸信息
        zoom_factor: 缩放因子，小于1表示缩小，大于1表示放大
        x_min: 原始标注框左上角x坐标
        y_min: 原始标注框左上角y坐标
        x_max: 原始标注框右下角x坐标
        y_max: 原始标注框右下角y坐标

    返回:
        tuple: (res_x_min, res_x_max, res_y_min, res_y_max) 缩放后标注框的坐标
    """
    ori_img_shape = src.shape

    # 计算缩放后的尺寸和偏移距离
    height_scale = ori_img_shape[0] * zoom_factor
    width_scale = ori_img_shape[1] * zoom_factor

    v_dis = 0.5 * (ori_img_shape[0] - height_scale)
    h_dis = 0.5 * (ori_img_shape[1] - width_scale)

    # 根据缩放因子大小计算缩放后的坐标
    if zoom_factor < 1:
        res_y_min = zoom_factor * y_min + v_dis
        res_y_max = zoom_factor * y_max + v_dis
        res_x_min = zoom_factor * x_min + h_dis
        res_x_max = zoom_factor * x_max + h_dis
    else:
        res_y_min = zoom_factor * y_min - v_dis
        res_y_max = zoom_factor * y_max - v_dis
        res_x_min = zoom_factor * x_min - h_dis
        res_x_max = zoom_factor * x_max - h_dis

    return res_x_min, res_x_max, res_y_min, res_y_max
