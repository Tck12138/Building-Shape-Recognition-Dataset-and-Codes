import arcpy
import os
from tqdm import tqdm
from arcpy.sa import *
import numpy as np
import time
import sys
from PIL import Image
from pathlib import Path
# "C:\Users\谭诚凯\Desktop\测试集数据平衡_2\C\test_balance_C_labels"
#拆分SHP
for type in ["SanCha"]:
    Building_Path = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_Shp.shp"
    Building_MBR_Path = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_MBR.shp"
    Filed_Building = ["FID","SHAPE@","Value"]
    Filed_Building_MBR = ["FID","SHAPE@","Value"]
    workspace = r"C:\Users\谭诚凯\Desktop\补充测试集\哥伦比亚特区\\"

    SHP_out_put_path = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_SHP_Seperate"
    MBR_out_put_Path = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_MBR_Seperate"

    SHP_raster_output_directory = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_SHP_raster"
    Mbr_raster_output_directory = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_MBR_raster"

    output_Con_tif_folder = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_raster_tif"

    # -------------------------- 请在这里修改路径 --------------------------
    INPUT_TIF_FOLDER = output_Con_tif_folder # 例如：r"D:\Data\TIF文件"
    OUTPUT_TIF_FOLDER = r"C:\Users\谭诚凯\Desktop\测试集数据平衡_2\\"+type+"\\test_balance_"+type+"_raster_png"
    RECURSIVE = False  # 是否递归处理子文件夹（True=是，False=否）
    # ----------------------------------------------------------------------
    #拆分SHP_and_sava
    arcpy.SplitByAttributes_analysis(Building_Path, SHP_out_put_path, ["Target_FID"])
    print("SHP had been seperated!")
    arcpy.SplitByAttributes_analysis(Building_MBR_Path, MBR_out_put_Path, ["Target_FID"])
    print("MBR has been seperated!")
    time.sleep(5)
    print("Seperate has been sloved!")
    #拆分SHP_and_sava
    time.sleep(10)
    #SHP转栅格
    def batch_vector_to_raster(input_folder, output_folder, cell_size=10):
        """
        批量矢量转栅格（修复要素类型参数错误）
        正确识别矢量文件并处理不同数据源
        """
        try:
            # 验证输入路径
            if not os.path.isdir(input_folder):
                raise Exception(f"输入路径不是有效文件夹: {input_folder}")
            
            # 创建输出文件夹
            os.makedirs(output_folder, exist_ok=True)
            print(f"输出文件夹: {output_folder}")

            # 支持的矢量文件扩展名（修正：仅用于文件过滤）
            vector_extensions = {".shp", ".geojson", ".json"}
            vector_files = []

            # 递归搜索所有矢量文件（区分文件夹和地理数据库）
            for root, _, files in os.walk(input_folder):
                # 处理地理数据库中的要素类
                if root.endswith(".gdb") or root.endswith(".mdb"):
                    arcpy.env.workspace = root
                    gdb_features = arcpy.ListFeatureClasses()  # 正确调用：不指定错误的要素类型
                    if gdb_features:
                        vector_files.extend([os.path.join(root, f) for f in gdb_features])
                    continue  # 地理数据库内无需再检查文件
                
                # 处理文件夹中的矢量文件（如shp、geojson）
                for file in files:
                    file_ext = os.path.splitext(file)[1].lower()
                    if file_ext in vector_extensions:
                        vector_files.append(os.path.join(root, file))

            # 诊断信息：输出找到的文件
            print(f"共找到 {len(vector_files)} 个矢量文件")
            if not vector_files:
                print("未找到矢量文件，请检查：")
                print("- 是否包含.shp、.gdb、.geojson等格式")
                print("- 文件是否未被占用或损坏")
                return

            # 处理每个矢量文件
            for vector_path in tqdm(vector_files, desc="转换进度"):
                try:
                    # 获取文件名和输出路径
                    file_name = os.path.splitext(os.path.basename(vector_path))[0]
                    output_raster = os.path.join(output_folder, f"{file_name}.tif")

                    # 跳过已存在文件
                    if os.path.exists(output_raster):
                        tqdm.write(f"已存在，跳过：{file_name}")
                        continue

                    # 检查Value字段（不区分大小写）
                    fields = [f.name.lower() for f in arcpy.ListFields(vector_path)]
                    if "value" not in fields:
                        tqdm.write(f"警告：{file_name} 无Value字段，已跳过")
                        continue

                    # 执行转换（修复环境设置）
                    arcpy.env.workspace = os.path.dirname(vector_path)  # 重置工作空间
                    arcpy.env.overwriteOutput = True
                    arcpy.FeatureToRaster_conversion(
                        in_features=vector_path,
                        field="Value",  # 假设字段名是Value（不区分大小写时已检查）
                        out_raster=output_raster,
                        cell_size=cell_size
                    )
                    tqdm.write(f"成功转换：{file_name}")

                except Exception as e:
                    tqdm.write(f"处理{file_name}失败：{str(e)}", file=sys.stderr)
                    continue

            print("批量处理完成！")

        except Exception as e:
            print(f"致命错误：{str(e)}", file=sys.stderr)
            sys.exit(1)


    cell_size = 0.00000091 

    batch_vector_to_raster(
            input_folder = SHP_out_put_path,
            output_folder = SHP_raster_output_directory,
            cell_size=cell_size
        )
    print("Shp has been turned to raster!")
    batch_vector_to_raster(
            input_folder = MBR_out_put_Path,
            output_folder = Mbr_raster_output_directory,
            cell_size=cell_size
        )
    print("Mbr has been turned to raster!")
    print("All has been turned to raster!")
    #SHP转栅格

    #栅格镶嵌
    try:
        print("程序开始运行...", flush=True)
        print("正在初始化环境...", flush=True)
    except Exception as e:
        # 若基础print失败，说明环境存在严重问题
        raise RuntimeError(f"print功能异常，可能是运行环境错误: {str(e)}")

    # --------------------------
    # 检查Spatial Analyst扩展许可
    # --------------------------
    try:
        if arcpy.CheckOutExtension("Spatial") != "CheckedOut":
            raise RuntimeError("无法获取Spatial Analyst扩展许可，请检查授权状态（是否已安装并激活）")
        print("已成功获取Spatial Analyst扩展许可", flush=True)
    except Exception as e:
        print(f"扩展许可检查失败: {str(e)}", flush=True)
        exit(1)  # 许可失败则终止程序

    # --------------------------
    # 设置路径与输出文件夹
    # --------------------------
    # 路径配置（请确认路径正确性）
    folder_tif_shp = SHP_raster_output_directory
    folder_tif_mbr = Mbr_raster_output_directory



    # 创建输出文件夹（处理权限问题）
    try:
        if not os.path.exists(output_Con_tif_folder):
            os.makedirs(output_Con_tif_folder)
            print(f"已创建输出文件夹: {output_Con_tif_folder}", flush=True)
        else:
            print(f"输出文件夹已存在: {output_Con_tif_folder}", flush=True)
    except PermissionError:
        print(f"权限错误: 无法创建/访问输出文件夹 {output_Con_tif_folder}（可能是只读文件夹或无权限）", flush=True)
        exit(1)
    except Exception as e:
        print(f"创建输出文件夹失败: {str(e)}", flush=True)
        exit(1)

    # --------------------------
    # 读取栅格文件列表（核心步骤）
    # --------------------------
    shp_rasters = []
    mbr_rasters = []

    # 读取SHP文件夹栅格
    try:
        print(f"正在读取SHP栅格文件夹: {folder_tif_shp}", flush=True)
        # 用os.listdir手动筛选.tif和.TIF文件
        all_files = os.listdir(folder_tif_shp)
        shp_rasters = [f for f in all_files if f.lower().endswith(".tif")]  # 不区分大小写
        if not shp_rasters:
            print(f"警告：SHP文件夹中未找到.tif/.TIF文件", flush=True)
        else:
            print(f"SHP文件夹读取到{len(shp_rasters)}个TIFF文件: {shp_rasters[:3]}...", flush=True)
    except Exception as e:
        print(f"读取SHP栅格失败: {str(e)}", flush=True)
        exit(1)
    # 读取MBR文件夹栅格
    try:
        print(f"正在读取SHP栅格文件夹: {folder_tif_shp}", flush=True)
        # 用os.listdir手动筛选.tif和.TIF文件
        all_files = os.listdir(folder_tif_shp)
        mbr_rasters = [f for f in all_files if f.lower().endswith(".tif")]  # 不区分大小写
        if not mbr_rasters:
            print(f"警告：SHP文件夹中未找到.tif/.TIF文件", flush=True)
        else:
            print(f"SHP文件夹读取到{len(mbr_rasters)}个TIFF文件: {mbr_rasters[:3]}...", flush=True)
    except Exception as e:
        print(f"读取SHP栅格失败: {str(e)}", flush=True)
        exit(1)

    # --------------------------
    # 验证栅格数量匹配
    # --------------------------
    try:
        if len(shp_rasters) != len(mbr_rasters):
            raise ValueError(f"栅格数量不匹配：SHP有{len(shp_rasters)}个，MBR有{len(mbr_rasters)}个")
        if len(shp_rasters) == 0:
            raise ValueError("未找到任何可处理的栅格文件（SHP和MBR文件夹均为空）")
        print(f"栅格数量验证通过，共{len(shp_rasters)}对文件", flush=True)
    except ValueError as e:
        print(f"数据验证失败: {str(e)}", flush=True)
        exit(1)

    # --------------------------
    # 处理每对栅格
    # --------------------------
    try:
        print("\n开始处理栅格对...", flush=True)
        for i in tqdm(range(len(shp_rasters)), desc="处理进度"):
            shp_name = shp_rasters[i]
            mbr_name = mbr_rasters[i]
            print(f"\n处理第{i+1}/{len(shp_rasters)}对: SHP={shp_name}, MBR={mbr_name}", flush=True)

            # 构建文件路径
            shp_path = os.path.join(folder_tif_shp, shp_name)
            mbr_path = os.path.join(folder_tif_mbr, mbr_name)

            # 检查文件是否存在（避免列表读取后文件被删除的情况）
            if not os.path.exists(shp_path):
                print(f"  跳过：SHP文件不存在 {shp_path}", flush=True)
                continue
            if not os.path.exists(mbr_path):
                print(f"  跳过：MBR文件不存在 {mbr_path}", flush=True)
                continue

            # 读取栅格
            try:
                raster_shp = Raster(shp_path)
                raster_mbr = Raster(mbr_path)
                print(f"  成功读取栅格数据（空间参考：{raster_shp.spatialReference.name}）", flush=True)
            except Exception as e:
                print(f"  读取栅格失败: {str(e)}（可能是文件损坏或格式不支持）", flush=True)
                continue

            # 设置处理范围
            try:
                arcpy.env.extent = raster_mbr.extent
                print(f"  已设置处理范围为MBR栅格范围", flush=True)
            except Exception as e:
                print(f"  设置处理范围失败: {str(e)}", flush=True)
                continue

            # 执行Con运算
            try:
                result_raster = Con((raster_shp == 255) & (raster_mbr == 0),raster_shp,1)
                # result_raster_final = Con(result_raster == 0, 255, 0) 
                print(f"  Con运算执行成功", flush=True)
            except Exception as e:
                print(f"  Con运算失败: {str(e)}（可能是栅格参数不匹配）", flush=True)
                continue

            # 保存结果
            try:
                output_path = os.path.join(output_Con_tif_folder, shp_name)
                result_raster.save(output_path)
                print(f"  结果已保存至: {output_path}", flush=True)
            except PermissionError:
                print(f"  保存失败：无权限写入 {output_path}（可能是只读文件）", flush=True)
                continue
            except Exception as e:
                print(f"  保存结果失败: {str(e)}", flush=True)
                continue

    except Exception as e:
        print(f"\n批量处理过程中发生致命错误: {str(e)}", flush=True)

    # --------------------------
    # 结束程序
    # --------------------------
    arcpy.CheckInExtension("Spatial")
    print("\n程序运行结束！", flush=True)
    def tif_to_png(input_dir: str, output_dir: str, recursive: bool = False):
        """
        将文件夹中的所有.tif/.tiff文件转换为.png格式（保留原文件名和分辨率）
        
        参数:
            input_dir: 输入文件夹路径（存放.tif文件的文件夹）
            output_dir: 输出文件夹路径（存放转换后的.png文件）
            recursive: 是否递归遍历子文件夹（默认False，仅处理当前文件夹）
        """
        # 验证输入文件夹
        input_path = Path(input_dir)
        if not input_path.exists() or not input_path.is_dir():
            print(f"❌ 错误：输入文件夹不存在或无效 -> {input_dir}")
            return

        # 创建输出文件夹（不存在则自动创建）
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 支持的TIF后缀（不区分大小写）
        tif_suffixes = (".tif", ".tiff", ".TIF", ".TIFF")

        # 遍历文件（递归/非递归）
        if recursive:
            tif_files = [f for f in input_path.rglob("*") if f.is_file() and f.suffix in tif_suffixes]
        else:
            tif_files = [f for f in input_path.iterdir() if f.is_file() and f.suffix in tif_suffixes]

        if not tif_files:
            print(f"ℹ️  提示：输入文件夹中未找到.tif/.tiff文件 -> {input_dir}")
            return

        # 开始转换
        print(f"✅ 找到 {len(tif_files)} 个.tif文件，开始转换...\n")
        success = 0
        fail = 0
        fail_list = []

        for tif_file in tif_files:
            try:
                # 保留原文件名，修改后缀为.png
                png_filename = tif_file.stem + ".png"
                png_save_path = output_path / png_filename

                # 打开TIF文件（保留原分辨率）并保存为PNG
                with Image.open(tif_file) as img:
                    # 直接保存，不改变分辨率（optimize=True仅优化文件大小，不影响像素）
                    img.save(png_save_path, format="PNG", optimize=True)

                success += 1
                print(f"✅ 成功：{tif_file.name} -> {png_filename}")
            except Exception as e:
                fail += 1
                fail_list.append((tif_file.name, str(e)))
                print(f"❌ 失败：{tif_file.name} -> 原因：{str(e)}")

        # 输出转换总结
        print("\n" + "="*50)
        print(f"转换完成！总计：{len(tif_files)} 个文件")
        print(f"成功：{success} 个 | 失败：{fail} 个")
        if fail_list:
            print("\n❌ 失败文件详情：")
            for fname, err in fail_list:
                print(f"- {fname}: {err}")


    print("开始.tif转.png")
    time.sleep(10)
    # 调用转换函数
    tif_to_png(
        input_dir=INPUT_TIF_FOLDER,
        output_dir=OUTPUT_TIF_FOLDER,
        recursive=RECURSIVE
    )
    #栅格镶嵌