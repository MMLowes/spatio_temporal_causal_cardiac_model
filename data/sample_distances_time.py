# -*- coding: utf-8 -*-
import argparse
import json
import numpy as np
import os
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from multiprocessing import Pool
from itertools import product
import tqdm

from sampling_methods import point_to_surf_distance_wSign, volatile_shapediameter_sampling_nonormal


def create_data(filename, time_sequence, config):
    print(filename)

    mesh_base = config["mesh_base"]
    align_base = config["align_base"]
    shape_diameter_path = config["shape_diameter_path"]
    sample_base = config["sample_base"]
    align_to = config["align_to"]
    align_time = config["align_time"]

    global_scale = config["global_scale"]
    scale_margin = config["scale_margin"]
    align_scale = global_scale * scale_margin

    n_uniform_samples = config["n_uniform_samples"]
    uniform_sample_range = config["uniform_sample_range"]
    n_surface_samples = config["n_surface_samples"]
    volatile_factor = config["volatile_factor"]
    volatile_threshold = config["volatile_threshold"]

    # Sigma for surface sampling: half the alignment scale, following NUDF convention
    sample_sigma = 5 * global_scale * 0.5 * scale_margin

    time_sequence = time_sequence[time_sequence != align_time]
    time_sequence = np.concatenate(([align_time], time_sequence))
    align_time = align_time.zfill(2)

    icp = None
    for i in time_sequence:
        i = str(i).zfill(2)
        time_filename = filename + "_" + i
        norm_file = align_base + time_filename + ".vtk"

        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(mesh_base + time_filename + ".vtk")
        reader.Update()
        pd = reader.GetOutput()

        # Translate to centre of mass (computed once at align_time)
        if i == align_time:
            com_filter = vtk.vtkCenterOfMass()
            com_filter.SetInputData(pd)
            com_filter.SetUseScalarsAsWeights(False)
            com_filter.Update()
            com = com_filter.GetCenter()

            t1 = vtk.vtkTransform()
            t1.Translate([-c for c in com])

        trans_filter = vtk.vtkTransformFilter()
        trans_filter.SetInputData(pd)
        trans_filter.SetTransform(t1)
        trans_filter.Update()
        pd_transformed = trans_filter.GetOutput()

        if time_filename == align_to + "_" + str(i):
            # Save template surface for ICP alignment of other subjects
            writer = vtk.vtkPolyDataWriter()
            writer.SetFileName(os.path.join(os.path.split(mesh_base)[0], "source_pd.vtk"))
            writer.SetInputData(pd_transformed)
            writer.Write()
            pd_transformed1 = pd_transformed
        else:
            reader = vtk.vtkPolyDataReader()
            reader.SetFileName(os.path.join(os.path.split(mesh_base)[0], "source_pd.vtk"))
            reader.Update()
            source_pd = reader.GetOutput()

            # Compute ICP transform at align_time, then reuse for all timesteps
            if i == align_time:
                icp = vtk.vtkIterativeClosestPointTransform()
                icp.SetSource(pd_transformed)
                icp.SetTarget(source_pd)
                icp.GetLandmarkTransform().SetModeToRigidBody()
                icp.Modified()
                icp.Update()

            transform_filter = vtk.vtkTransformPolyDataFilter()
            transform_filter.SetInputData(pd_transformed)
            transform_filter.SetTransform(icp)
            transform_filter.Update()
            pd_transformed1 = transform_filter.GetOutput()

        # Scale to fit within unit sphere with margin
        t2 = vtk.vtkTransform()
        t2.Scale((align_scale,) * 3)

        scale_filter = vtk.vtkTransformFilter()
        scale_filter.SetInputData(pd_transformed1)
        scale_filter.SetTransform(t2)
        scale_filter.Update()
        pd_scale = scale_filter.GetOutput()

        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(norm_file)
        writer.SetInputData(pd_scale)
        writer.Write()

    # Sample coordinate-distance pairs using shape diameter function (NUDF)
    os.makedirs(os.path.join(sample_base, filename), exist_ok=True)
    for i in time_sequence:
        i = str(i).zfill(2)
        time_filename = filename + "_" + str(i)
        norm_file = align_base + time_filename + ".vtk"

        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(norm_file)
        reader.Update()
        surf = reader.GetOutput()

        uniform_points = np.vstack((
            np.random.uniform(-uniform_sample_range, uniform_sample_range, n_uniform_samples),
            np.random.uniform(-uniform_sample_range, uniform_sample_range, n_uniform_samples),
            np.random.uniform(-uniform_sample_range, uniform_sample_range, n_uniform_samples),
        )).T
        uniform_dist = point_to_surf_distance_wSign(uniform_points, surf)

        sd_path = os.path.join(shape_diameter_path, time_filename)
        in_points, out_points, in_dist, out_dist = volatile_shapediameter_sampling_nonormal(
            [norm_file, 2 * sample_sigma, n_surface_samples, volatile_factor, volatile_threshold, sd_path]
        )

        point_array = np.concatenate([uniform_points, in_points, out_points], axis=0)
        sdf_array = np.concatenate([uniform_dist, in_dist, out_dist], axis=0)
        time_array = np.expand_dims(np.ones(point_array.shape[0]) * int(i), 1)
        full_array = np.concatenate([point_array, np.expand_dims(sdf_array, 1), time_array], axis=1)

        out_path = os.path.join(sample_base, filename, "samples_" + i + ".npz")
        np.savez(out_path, pos=full_array[full_array[:, 3] > 0, :], neg=full_array[full_array[:, 3] < 0, :])


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--config", "-c",
        default=os.path.join(os.path.dirname(__file__), "data_config.json"),
        help="Path to data_config.json",
    )
    args = arg_parser.parse_args()

    config = json.load(open(args.config))

    align_to = config["align_to"]
    time_sequence = np.arange(config["time_start"], config["time_end"], config["time_step"]).astype(str)

    fileids = []
    with open(config["patient_ids_file"]) as f:
        for line in f:
            subject = line.strip()
            if subject != align_to:
                fileids.append(subject)

    # Process the template subject first (single-threaded to write source_pd.vtk)
    create_data(align_to, time_sequence, config)

    # Process remaining subjects in parallel
    worker_args = list(product(fileids, [time_sequence], [config]))
    with Pool(config["n_workers"]) as p:
        list(tqdm.tqdm(p.starmap(create_data, worker_args), total=len(fileids)))
