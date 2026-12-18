def export_inputs(self, skip_exist=True):
    self.world_mirror_dir = f"{self.root_path}/render_results/{self.results_path}/world_mirror_data"

    if not (skip_exist and os.path.exists(f"{self.world_mirror_dir}/cameras.json")):
        os.makedirs(f"{self.world_mirror_dir}/images", exist_ok=True)

        # Multiprocess assignment: each rank processes its own frames.
        process_list = np.arange(len(self.fnames))[self.rank::self.world_size]

        # Camera dictionary for this rank.
        local_camera_dict = {"extrinsics": [], "intrinsics": []}
        # Collect image-save tasks as (image, save_path).
        save_tasks = []
        for gi in process_list:
            fname = self.fnames[gi]
            view_id, traj_id, frame_id = fname.split("/")
            if view_id.startswith("render_results"):
                camera_id = f"pano-{frame_id}"
            else:
                camera_id = f"{view_id}-{traj_id}-{frame_id}"

            local_camera_dict["extrinsics"].append({
                "camera_id": camera_id,
                "matrix": self.ref_w2cs[gi].inverse().cpu().numpy().tolist()
            })
            local_camera_dict["intrinsics"].append({
                "camera_id": camera_id,
                "matrix": self.ref_Ks[gi].cpu().numpy().tolist()
            })
            save_tasks.append((self.ref_frames[gi], f"{self.world_mirror_dir}/images/{camera_id}.png"))

        # Use multithreading to speed up image saving.
        def _save_image(args):
            img, path = args
            img.save(path)

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_save_image, save_tasks))

        color_print(f"[Rank{self.rank}] Saved {len(save_tasks)} world mirror images.", "info")

        # Synchronize camera_dict across all ranks.
        all_camera_dicts = [None] * self.world_size
        dist.all_gather_object(all_camera_dicts, local_camera_dict)

        # Rank 0 merges and saves cameras.json.
        if self.rank == 0:
            merged_camera_dict = {"num_cameras": 0, "extrinsics": [], "intrinsics": []}
            for rank_dict in all_camera_dicts:
                if rank_dict is not None:
                    merged_camera_dict["extrinsics"].extend(rank_dict["extrinsics"])
                    merged_camera_dict["intrinsics"].extend(rank_dict["intrinsics"])
            merged_camera_dict["num_cameras"] = len(merged_camera_dict["extrinsics"])
            with open(f"{self.world_mirror_dir}/cameras.json", "w") as f:
                json.dump(merged_camera_dict, f, indent=2)
            color_print(f"[Rank0] Saved cameras.json with {merged_camera_dict['num_cameras']} cameras.", "info")

        dist.barrier()

    self.name_map = {}
    merged_camera_dict = json.load(open(f"{self.world_mirror_dir}/cameras.json", "r"))
    world_mirror_cam_ids = []
    for cam in merged_camera_dict["extrinsics"]:
        world_mirror_cam_ids.append(cam["camera_id"])
    world_mirror_cam_ids.sort()
    for i in range(len(world_mirror_cam_ids)):
        camera_id = world_mirror_cam_ids[i]
        if camera_id.startswith("pano-"):
            view_id, traj_id, fname_id = "render_results", "pano_bank", camera_id.split("-")[1]
        else:
            view_id, traj_id, fname_id = camera_id.split("-")
        self.name_map[f"{view_id}/{traj_id}/{fname_id}"] = str(i).zfill(4)

    print("WorldMirror inputs saved:", len(self.name_map),flush=True)
