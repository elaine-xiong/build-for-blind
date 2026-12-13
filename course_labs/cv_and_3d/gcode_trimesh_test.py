import numpy as np
import trimesh
from pygcode import Line
from pygcode.gcodes import (
    GCodeRapidMove,  # G0
    GCodeLinearMove, # G1
    GCodeAbsoluteDistanceMode  # G90
)

# 加载STL文件
mesh = trimesh.load_mesh(r'D:\vscode python\2spring\Minecraft_Steve_Wall_Art.stl')

# 切片参数
layer_height = 0.05  # 每层高度（mm）
feed_rate = 1500.0     # 进给速度（mm/min）
spindle_speed = 10000  # 主轴转速（RPM）

# 进行切片
slices = mesh.section_multiplane(
    plane_origin=mesh.bounds[0],
    plane_normal=[0, 0, 1],
    heights=np.arange(mesh.bounds[0][2], mesh.bounds[1][2], layer_height)
)

# 生成G-code
gcode_lines = []

# 初始化设置
gcode_lines.append(Line('; === 初始化设置 ==='))
gcode_lines.append(Line(str(GCodeAbsoluteDistanceMode())))  # G90 绝对坐标
gcode_lines.append(Line('G21'))  # 毫米单位
gcode_lines.append(Line(f'S{spindle_speed}'))  # 主轴转速
gcode_lines.append(Line('M3'))  # 主轴正转

# 逐层处理
for i, section in enumerate(slices):
    z = mesh.bounds[0][2] + i * layer_height
    gcode_lines.append(Line(f'; === 第 {i+1} 层, Z={z:.2f}mm ==='))

    # Z轴快速移动
    gcode_lines.append(Line(str(GCodeRapidMove(Z=z))))

    if section is not None:
        for path in section.paths:
            if len(path) == 0:
                continue

            # 移动到路径起点
            first_point = section.vertices[path[0]]
            gcode_lines.append(Line(str(GCodeRapidMove(
                X=first_point[0],
                Y=first_point[1]
            ))))

            # 沿路径加工移动
            for point in path[1:]:
                if point >= len(section.vertices):
                    continue
                x, y, _ = section.vertices[point]
                gcode_lines.append(Line(str(GCodeLinearMove(X=x, Y=y, F=feed_rate))))

            # 闭合路径
            gcode_lines.append(Line(str(GCodeLinearMove(
                X=first_point[0],
                Y=first_point[1],
                F=float(feed_rate)
            ))))

# 结束程序
gcode_lines.append(Line('; === 程序结束 ==='))
gcode_lines.append(Line('M5'))         # 主轴停止
gcode_lines.append(Line('G0 X0 Y0'))   # 回到原点
gcode_lines.append(Line('M2'))         # 程序结束

# 写入文件
with open('output.gcode', 'w') as f:
    f.write('\n'.join(str(line) for line in gcode_lines))

print(f"共生成 {len(gcode_lines)} 行指令")