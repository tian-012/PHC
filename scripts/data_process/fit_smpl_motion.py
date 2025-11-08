import glob
import os
import sys
import pdb
import os.path as osp
sys.path.append(os.getcwd())

import torch.multiprocessing as mp
from smpl_sim.utils import torch_utils
from smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonMotion, SkeletonState
from scipy.spatial.transform import Rotation as sRot
import numpy as np
import torch
from smpl_sim.smpllib.smpl_parser import (
    SMPL_Parser,
    SMPLH_Parser,
    SMPLX_Parser, 
)

import joblib
import torch
import torch.nn.functional as F
import math
from smpl_sim.utils.pytorch3d_transforms import axis_angle_to_matrix
from torch.autograd import Variable
from tqdm import tqdm
from smpl_sim.smpllib.smpl_joint_names import SMPL_MUJOCO_NAMES, SMPL_BONE_ORDER_NAMES, SMPLH_BONE_ORDER_NAMES, SMPLH_MUJOCO_NAMES
from phc.utils.torch_humanoid_batch import Humanoid_Batch
from smpl_sim.utils.smoothing_utils import gaussian_kernel_1d, gaussian_filter_1d_batch
from easydict import EasyDict
import hydra
from omegaconf import DictConfig, OmegaConf

#读取单个AMASS原始.npz文件，提取关键运动信息并做初步处理
def load_amass_data(data_path):
    entry_data = dict(np.load(open(data_path, "rb"), allow_pickle=True))

    if not 'mocap_framerate' in  entry_data:  #过滤无帧率信息的无效数据
        return 
    framerate = entry_data['mocap_framerate']  #运动捕捉帧率


    root_trans = entry_data['trans']  #根节点（骨盆）位置
    #AMASS原始pose是66维（22关节*3维），补全为72维
    pose_aa = np.concatenate([entry_data['poses'][:, :66], np.zeros((root_trans.shape[0], 6))], axis = -1)
    betas = entry_data['betas']  #SMPL体型参数（10维）
    gender = entry_data['gender'] #性别（male/female/neutral)
    N = pose_aa.shape[0]  #运动总帧数
    return {
        "pose_aa": pose_aa,
        "gender": gender,
        "trans": root_trans, 
        "betas": betas,
        "fps": framerate
    }
    
def process_motion(key_names, key_name_to_pkls, cfg):
    device = torch.device("cpu")

    #计算机器人关节位置
    humanoid_fk = Humanoid_Batch(cfg.robot) # load forward kinematics model前向运动学模型
    num_augment_joint = len(cfg.robot.extend_config)  #机器人扩展关节数量

    #### Define corresonpdances between h1 and smpl joints  映射
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick = [i[0] for i in cfg.robot.joint_matches]  #待对齐关节
    smpl_joint_pick = [i[1] for i in cfg.robot.joint_matches]  #对应的SMPL关节
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]  #关节名转换为索引
    smpl_joint_pick_idx = [SMPL_BONE_ORDER_NAMES.index(j) for j in smpl_joint_pick]

    #初始化parser
    smpl_parser_n = SMPL_Parser(model_path="data/smpl", gender="neutral")
    #加载预优化的SMPL体型参数
    shape_new, scale = joblib.load(f"data/{cfg.robot.humanoid_type}/shape_optimized_v1.pkl") # TODO: run fit_smple_shape to get this
    
    
    all_data = {}
    pbar = tqdm(key_names, position=0, leave=True)
    for data_key in pbar:
        amass_data = load_amass_data(key_name_to_pkls[data_key])  #加载单条数据
        if amass_data is None: continue  #跳过无效数据
        skip = int(amass_data['fps']//30)  #帧率下采样
        trans = torch.from_numpy(amass_data['trans'][::skip])  #根节点位置下采样
        N = trans.shape[0]
        pose_aa_walk = torch.from_numpy(amass_data['pose_aa'][::skip]).float()  #姿态下采样
        
        if N < 10:  #少于10帧运动无意义，跳过
            print("to short")
            continue

        with torch.no_grad():
            #输入：姿态+体型+根位置  输出：顶点+关节
            verts, joints = smpl_parser_n.get_joints_verts(pose_aa_walk, shape_new, trans)
            root_pos = joints[:, 0:1]
            joints = (joints - joints[:, 0:1]) * scale.detach() + root_pos  #缩放
        joints[..., 2] -= verts[0, :, 2].min().item() #地面对齐：将SMPL模型的最低顶点对齐到Z=0平面
        
            
        offset = joints[:, 0] - trans
        root_trans_offset = (trans + offset).clone()



        gt_root_rot_quat = torch.from_numpy((sRot.from_rotvec(pose_aa_walk[:, :3]) * sRot.from_quat([0.5, 0.5, 0.5, 0.5]).inv()).as_quat()).float() # can't directly use this 
        gt_root_rot = torch.from_numpy(sRot.from_quat(torch_utils.calc_heading_quat(gt_root_rot_quat)).as_rotvec()).float() # so only use the heading. 
        
        # def dof_to_pose_aa(dof_pos):
        dof_pos = torch.zeros((1, N, humanoid_fk.num_dof, 1))#机器人关节角度初始值

        dof_pos_new = Variable(dof_pos.clone(), requires_grad=True)  #关节角度
        root_rot_new = Variable(gt_root_rot.clone(), requires_grad=True)  #根节点姿态
        root_pos_offset = Variable(torch.zeros(1, 3), requires_grad=True) #根节点位置偏移
        # optimizer_pose = torch.optim.Adam([dof_pos_new],lr=0.01)
        # optimizer_root = torch.optim.Adam([root_rot_new, root_pos_offset],lr=0.01)
        optimizer = torch.optim.Adam([dof_pos_new, root_rot_new, root_pos_offset],lr=0.02)  #优化器

        #高斯平滑核参数（用于优化过程中平滑关节角度，避免抖动）
        kernel_size = 5  # Size of the Gaussian kernel
        sigma = 0.75  # Standard deviation of the Gaussian kernel
        B, T, J, D = dof_pos_new.shape    

        #优化迭代（default500次）
        for iteration in range(cfg.get("fitting_iterations", 500)):
            #1. 生成机器人的姿态数据
            pose_aa_h1_new = torch.cat([root_rot_new[None, :, None], humanoid_fk.dof_axis * dof_pos_new, torch.zeros((1, N, num_augment_joint, 3)).to(device)], axis = 2)
            #2. 计算机器人关节位置
            fk_return = humanoid_fk.fk_batch(pose_aa_h1_new, root_trans_offset[None, ] + root_pos_offset )
            #3.计算误差（机器人关节位置 vs SMPL关节位置）
            if num_augment_joint > 0:
                diff = fk_return.global_translation_extend[:, :, robot_joint_pick_idx] - joints[:, smpl_joint_pick_idx]
            else:
                diff = fk_return.global_translation[:, :, robot_joint_pick_idx] - joints[:, smpl_joint_pick_idx]
            #4.定义损失函数（关节位置误差+关节角度正则化，避免角度过大）
            loss_g = diff.norm(dim = -1).mean() + 0.01 * torch.mean(torch.square(dof_pos_new))
            loss = loss_g
            #5. 梯度下降更新参数
            optimizer.zero_grad()
            # optimizer_pose.zero_grad()
            # optimizer_root.zero_grad()

            loss.backward()
            optimizer.step()
            # optimizer_pose.step()
            # optimizer_root.step()

            #6. 关节角度clamping(限制在机器人关节的物理范围内）
            dof_pos_new.data.clamp_(humanoid_fk.joints_range[:, 0, None], humanoid_fk.joints_range[:, 1, None])

            pbar.set_description_str(f"{data_key}-Iter: {iteration} \t {loss.item() * 1000:.3f}")  #更新进度条
            #7. 关节角度平滑
            dof_pos_new.data = gaussian_filter_1d_batch(dof_pos_new.squeeze().transpose(1, 0)[None, ], kernel_size, sigma).transpose(2, 1)[..., None]
            
            # from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import
            # import matplotlib.pyplot as plt
            
            # j3d = fk_return.global_translation[0, :, :, :].detach().numpy()
            # j3d_joints = joints.detach().numpy()
            # idx = 0
            # fig = plt.figure()
            # ax = fig.add_subplot(111, projection='3d')
            # ax.view_init(90, 0)
            # ax.scatter(j3d[idx, :,0], j3d[idx, :,1], j3d[idx, :,2])
            # ax.scatter(j3d_joints[idx, :,0], j3d_joints[idx, :,1], j3d_joints[idx, :,2])

            # ax.set_xlabel('X Label')
            # ax.set_ylabel('Y Label')
            # ax.set_zlabel('Z Label')
            # drange = 1
            # ax.set_xlim(-drange, drange)
            # ax.set_ylim(-drange, drange)
            # ax.set_zlim(-drange, drange)
            # plt.show()
            
        dof_pos_new.data.clamp_(humanoid_fk.joints_range[:, 0, None], humanoid_fk.joints_range[:, 1, None])  #最终关节角度 clamping
        # 生成最终的机器人姿态数据
        pose_aa_h1_new = torch.cat([root_rot_new[None, :, None], humanoid_fk.dof_axis * dof_pos_new, torch.zeros((1, N, num_augment_joint, 3)).to(device)], axis = 2)
        #根节点最终位置（初始位置 + 优化偏移）
        root_trans_offset_dump = (root_trans_offset + root_pos_offset ).clone()

        # move to ground
        # 1.using the lowest body pos in motion
        # height_diff = fk_return.global_translation[..., 2].min().item() 

        # 2.using the lowest point of mesh in motion 最终地面对齐（基于机器人网格的最低顶点，确保完全接触地面）
        combined_mesh = humanoid_fk.mesh_fk(pose_aa_h1_new[:, :1].detach(), root_trans_offset_dump[None, :1].detach())
        height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()  #机器人mesh最低值
        
        root_trans_offset_dump[..., 2] -= height_diff
        joints_dump = joints.numpy().copy()
        joints_dump[..., 2] -= height_diff  #SMPL关节也对齐地面

        #封装处理后的运动数据
        data_dump = {
                    "root_trans_offset": root_trans_offset_dump.squeeze().detach().numpy(),
                    "pose_aa": pose_aa_h1_new.squeeze().detach().numpy(),   
                    "dof": dof_pos_new.squeeze().detach().numpy(), 
                    "root_rot": sRot.from_rotvec(root_rot_new.detach().numpy()).as_quat(),
                    "smpl_joints": joints_dump, 
                    "fps": 30
                    }
        all_data[data_key] = data_dump #存入批量数据字典
    return all_data
        

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg : DictConfig) -> None:
    if "amass_root" in cfg: #从配置中获取AMASS数据集根路径
        amass_root = cfg.amass_root
    else:
        raise ValueError("amass_root is not specified in the config")
    #1. 递归搜索amass_root下所有.npz文件
    all_pkls = glob.glob(f"{amass_root}/**/*.npz", recursive=True)
    #2. 生成数据标识->文件路径的映射字典
    split_len = len(amass_root.split("/"))
    key_name_to_pkls = {"0-" + "_".join(data_path.split("/")[split_len:]).replace(".npz", ""): data_path for data_path in all_pkls}
    #3. 生成所有数据的标识列表
    key_names = ["0-" + "_".join(data_path.split("/")[split_len:]).replace(".npz", "") for data_path in all_pkls]
    if not cfg.get("fit_all", False):  #是否处理all
        requested = cfg.get("motion_name")
        if requested is None:
            key_names = ["0-Transitions_mocap_mazen_c3d_dance_stand_poses"]
        else:
            # 允许用户输入带或不带 "0-" 前缀的键名
            candidate_keys = [requested]
            if not requested.startswith("0-"):
                candidate_keys.append(f"0-{requested}")

            match = next((k for k in candidate_keys if k in key_name_to_pkls), None)

            # 如果没有直接命中，尝试按后缀匹配（便于只写文件名）
            if match is None:
                suffix_matches = [
                    k for k in key_name_to_pkls
                    if k.endswith(requested)
                ]
                if len(suffix_matches) == 1:
                    match = suffix_matches[0]
                elif len(suffix_matches) > 1:
                    raise KeyError(
                        f"motion_name '{requested}' 对应多个候选项，请使用完整键名：\n"
                        + "\n".join(sorted(suffix_matches))
                    )

            if match is None:
                available = sorted(key_name_to_pkls.keys())
                raise KeyError(
                    f"motion_name '{requested}' 不在可用数据列表中。\n"
                    "请确认: 1) '+amass_root' 路径下存在对应的 .npz 文件; "
                    "2) motion_name 使用的是以下键之一 (可含 '0-' 前缀或完整路径后缀):\n"
                    + "\n".join(available)
                )

            key_names = [match]
    
    torch.set_num_threads(1) # 限制每个额进程的PyTorch线程数为1, 避免多进程线程竞争
    mp.set_sharing_strategy('file_descriptor') # 内存共享
    #任务分片
    jobs = key_names
    num_jobs = 30
    chunk = np.ceil(len(jobs)/num_jobs).astype(int)
    jobs= [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
    job_args = [(jobs[i], key_name_to_pkls, cfg) for i in range(len(jobs))]
    # 多进程执行与结果合并
    if len(job_args) == 1:
        all_data = process_motion(key_names, key_name_to_pkls, cfg)
    else:
        try:
            pool = mp.Pool(num_jobs)   # multi-processing
            all_data_list = pool.starmap(process_motion, job_args)
        except KeyboardInterrupt:
            pool.terminate()
            pool.join()
        all_data = {}
        for data_dict in all_data_list:
            all_data.update(data_dict)
    # import ipdb; ipdb.set_trace()
    #保存处理结果
    if len(all_data) == 1:
        #若仅处理1条数据：保存到singles目录，文件名用key_name
        data_key = list(all_data.keys())[0]
        os.makedirs(f"data/{cfg.robot.humanoid_type}/v1/singles", exist_ok=True)
        dumped_file = f"data/{cfg.robot.humanoid_type}/v1/singles/{data_key}.pkl"
        print(dumped_file)
        joblib.dump(all_data, dumped_file)
    #多条数据：保存为amass_all.pkl, 存到v1目录
    else:
        os.makedirs(f"data/{cfg.robot.humanoid_type}/v1/", exist_ok=True)
        joblib.dump(all_data, f"data/{cfg.robot.humanoid_type}/v1/amass_all.pkl")
    


if __name__ == "__main__":
    main()
