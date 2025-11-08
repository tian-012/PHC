import os
import sys
import time
import argparse
import pdb
import os.path as osp
import glob

sys.path.append(os.getcwd())


from smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree
import torch

import numpy as np
import math
from copy import deepcopy
from collections import defaultdict
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as sRot
import joblib
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

def add_visual_capsule(scene, point1, point2, radius, rgba):
    """Adds one capsule to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return
    scene.ngeom += 1  # increment ngeom
    # initialise a new capsule, add it to the scene using mjv_makeConnector
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom-1],  #初始化胶囊体并添加到场景
                        mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.zeros(9), rgba.astype(np.float32))
    mujoco.mjv_makeConnector(scene.geoms[scene.ngeom-1],  #定义胶囊体的两个端点（用于表示骨骼）
                            mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                            point1[0], point1[1], point1[2],
                            point2[0], point2[1], point2[2])

def key_call_back( keycode): #"""处理用户按键事件"""
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    if chr(keycode) == "R":
        print("Reset")
        time_step = 0
    elif chr(keycode) == " ":
        print("Paused")
        paused = not paused
    elif chr(keycode) == "T":
        print("next")
        motion_id += 1
        curr_motion_key = motion_data_keys[motion_id]
        print(curr_motion_key)
    else:
        print("not mapped", chr(keycode))
    
    
        
@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg : DictConfig) -> None:
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    device = torch.device("cpu")
    #humanoid_xml = cfg.robot.asset.assetFileName
    humanoid_xml = to_absolute_path(cfg.robot.asset.assetFileName)
    sk_tree = SkeletonTree.from_mjcf(humanoid_xml)
    
    curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused = 0, 1, 0, set(), 0, 1/30, False
    #motion_file = f"data/g1/v1/singles/0-Transitions_mocap_mazen_c3d_hmr4d_results_phc.pkl"
    #motion_file = f"data/{cfg.robot.humanoid_type}/v1/singles/{cfg.motion_name}.pkl"
    #print(motion_file)
    #motion_data = joblib.load(motion_file)

    singles_dir = to_absolute_path(f"data/{cfg.robot.humanoid_type}/v1/singles")
    available_pkls = {
        os.path.splitext(os.path.basename(path))[0]: path
        for path in glob.glob(os.path.join(singles_dir, "*.pkl"))
    }

    requested_key = cfg.get("motion_name")
    selected_path = None

    if requested_key is None:
        if not available_pkls:
            raise FileNotFoundError(
                f"未在 {singles_dir} 找到任何动作数据，请先运行 fit_smpl_motion.py 生成 .pkl 文件。"
            )
        requested_key = sorted(available_pkls.keys())[0]
        selected_path = available_pkls[requested_key]
    else:
        candidate_keys = [requested_key]
        if not requested_key.startswith("0-"):
            candidate_keys.append(f"0-{requested_key}")

        selected_key = next((key for key in candidate_keys if key in available_pkls), None)

        if selected_key is None:
            suffix_matches = [key for key in available_pkls if key.endswith(requested_key)]
            if len(suffix_matches) == 1:
                selected_key = suffix_matches[0]
            elif len(suffix_matches) > 1:
                raise KeyError(
                    f"motion_name '{requested_key}' 匹配到多段动作，请使用完整键名：\n"
                    + "\n".join(sorted(suffix_matches))
                )

        if selected_key is None:
            raise KeyError(
                f"未在 {singles_dir} 找到名为 '{requested_key}' 的动作。可选键名包括：\n"
                + "\n".join(sorted(available_pkls.keys()))
            )

        requested_key = selected_key
        selected_path = available_pkls[selected_key]

    print(selected_path)
    motion_data = joblib.load(selected_path)

    motion_data_keys = list(motion_data.keys())
    
    
    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    
    
    RECORDING = False
    
    mj_model.opt.timestep = dt

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_call_back) as viewer:
        for _ in range(50):
            add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([1, 0, 0, 1]))
        # for _ in range(24):
        #     add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([0, 1, 0, 1]))
        # Close the viewer automatically after 30 wall-seconds.
        while viewer.is_running():
            step_start = time.time()
            curr_motion_key = motion_data_keys[motion_id]
            curr_motion = motion_data[curr_motion_key]
            curr_time = int(time_step/dt) % curr_motion['dof'].shape[0]

            mj_data.qpos[:3] = curr_motion['root_trans_offset'][curr_time]
            mj_data.qpos[3:7] = curr_motion['root_rot'][curr_time][[3, 0, 1, 2]]
            #mj_data.qpos[7:] = curr_motion['dof'][curr_time]
            dof_slice = curr_motion['dof'][curr_time]
            expected_dof = mj_model.nq - 7
            if dof_slice.shape[0] != expected_dof:
                raise ValueError(
                    f"当前机器人模型需要 {expected_dof} 个关节自由度，但动作数据提供了 {dof_slice.shape[0]} 个。\n"
                    "请确认 Hydra 配置中的 robot.asset.assetFileName 与拟合得到的数据属于同一个机器人。"
                )
            mj_data.qpos[7:] = dof_slice

            mujoco.mj_forward(mj_model, mj_data)
            if not paused:
                time_step += dt

            # pose_aa_h1_new = torch.cat([torch.from_numpy(sRot.from_quat(root_rot).as_rotvec()[None, :, None]), H1_ROTATION_AXIS * dof_pos[None, ..., None], torch.zeros((1, 1, 2, 3))], axis = 2).float()
            # for i in range(rg_pos_t.shape[1]):
            #     if not i in [20, 21, 22]:
            #         continue
            #     viewer.user_scn.geoms[i].pos = rg_pos_t[0, i]
                # viewer.user_scn.geoms[i].pos = mj_data.xpos[:][i]
            
            joint_gt = motion_data[curr_motion_key]['smpl_joints']
            
            for i in range(joint_gt.shape[1]):
                viewer.user_scn.geoms[i].pos = joint_gt[curr_time, i]
            # joints_opt = kps_dict['j3d_h1'].squeeze()#[h1_joint_pick_idx]
            # for i in range(len(joints_opt)):
            #     viewer.user_scn.geoms[i].pos = joints_opt[i]
                

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()
            time_until_next_step = mj_model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            # if RECORDING and time_step > motion_len:
            #     curr_start += num_motions
            #     motion_lib.load_motions(skeleton_trees=[sk_tree] * num_motions, gender_betas=[torch.zeros(17)] * num_motions, limb_weights=[np.zeros(10)] * num_motions, random_sample=False, start_idx=curr_start)
            #     time_step = 0

if __name__ == "__main__":
    main()
