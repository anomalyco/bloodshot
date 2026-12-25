extends SceneTree
## Runtime sampler for an exported performance GLB; src/host/character/performance_godot.blood starts it.
## GLTFDocument is the game's load path, not the editor importer.
var opts := {}


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	await process_frame
	quit(_main())


func _main() -> int:
	opts = _args(OS.get_cmdline_user_args())
	var glb := str(opts.get("glb", ""))
	var out := str(opts.get("out", ""))
	var payload := {"ok": false, "engine": Engine.get_version_info()["string"]}
	if glb == "" or out == "":
		return _write(payload, out, "missing --glb or --out", 2)
	var fps := float(opts.get("fps", "30"))
	var frames := int(opts.get("frames", "0"))
	if fps <= 0.0 or frames <= 0:
		return _write(payload, out, "bad --fps or --frames", 2)
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	if document.append_from_file(glb, state) != OK:
		return _write(payload, out, "cannot load " + glb, 3)
	# generate_scene defaults to bake_fps=30. Keep the source clock, or a 24/25
	# fps clip is resampled and planted feet move by millimetres.
	var scene := document.generate_scene(state, fps)
	root.add_child(scene)
	var skeleton := _find(scene, "Skeleton3D") as Skeleton3D
	var player := _find(scene, "AnimationPlayer") as AnimationPlayer
	if skeleton == null or player == null:
		return _write(payload, out, "no Skeleton3D or AnimationPlayer", 3)
	var anim_name := str(opts.get("animation", "Capture"))
	if not player.has_animation(anim_name):
		return _write(payload, out, "missing animation " + anim_name, 3)
	var animation: Animation = player.get_animation(anim_name)
	var indices := []
	var names := []
	for name in str(opts.get("joints", "")).split(",", false):
		var bone := skeleton.find_bone(name)
		if bone >= 0:
			indices.append(bone)
			names.append(name)
	var root_bone := skeleton.find_bone("Root")
	var seek := _sample(player, skeleton, anim_name, indices, root_bone, frames, fps, false)
	var advance := _sample(player, skeleton, anim_name, indices, root_bone, frames, fps, true)
	var keys := [1 << 30, -1]
	for track in range(animation.get_track_count()):
		var count := animation.track_get_key_count(track)
		keys = [min(keys[0], count), max(keys[1], count)]
	payload = {
		"ok": true,
		"engine": Engine.get_version_info()["string"],
		"animation": {"name": anim_name, "length": animation.length,
			"loop_mode": animation.loop_mode, "tracks": animation.get_track_count(),
			"keys_min": keys[0], "keys_max": keys[1]},
		"skeleton": _vec(skeleton.global_transform.origin) + _basis(skeleton.global_transform.basis),
		"bones": _bones(skeleton),
		"joints": names,
		"seek": seek["poses"], "seek_time": seek["times"],
		"advance": advance["poses"], "advance_time": advance["times"],
		"root": seek["roots"],
	}
	return _write(payload, out, "", 0)


func _sample(player: AnimationPlayer, skeleton: Skeleton3D, anim_name: String, indices: Array, root_bone: int, frames: int, fps: float, advance: bool) -> Dictionary:
	var poses := []
	var times := []
	var roots := []
	player.stop()
	player.play(anim_name)
	player.seek(0.0, true)
	for i in range(frames):
		if i > 0:
			if advance:
				player.advance(1.0 / fps)
			else:
				player.seek(float(i) / fps, true)
		skeleton.force_update_all_bone_transforms()
		var frame := []
		for bone in indices:
			frame.append(_vec(skeleton.get_bone_global_pose(bone).origin))
		poses.append(frame)
		times.append(player.current_animation_position)
		if root_bone >= 0:
			var pose := skeleton.get_bone_global_pose(root_bone)
			roots.append(_vec(pose.origin) + _basis(pose.basis))
	return {"poses": poses, "times": times, "roots": roots}


func _find(scene: Node, type: String) -> Node:
	var nodes := scene.find_children("*", type, true, false)
	return nodes[0] if not nodes.is_empty() else null


func _bones(skeleton: Skeleton3D) -> Dictionary:
	var out := {}
	for bone in range(skeleton.get_bone_count()):
		var parent := skeleton.get_bone_parent(bone)
		var rest := skeleton.get_bone_rest(bone).origin
		out[skeleton.get_bone_name(bone)] = [
			skeleton.get_bone_name(parent) if parent >= 0 else "", rest.x, rest.y, rest.z]
	return out


func _vec(value: Vector3) -> Array:
	return [value.x, value.y, value.z]


func _basis(value: Basis) -> Array:
	return [value.x.x, value.x.y, value.x.z,
		value.y.x, value.y.y, value.y.z,
		value.z.x, value.z.y, value.z.z]


func _args(argv: PackedStringArray) -> Dictionary:
	var out := {}
	for raw in argv:
		var text := str(raw)
		if not text.begins_with("--"):
			continue
		var body := text.substr(2)
		var at := body.find("=")
		if at < 0:
			out[body] = ""
		else:
			out[body.substr(0, at)] = body.substr(at + 1)
	return out


func _write(payload: Dictionary, out: String, error: String, code: int) -> int:
	if error != "":
		payload["error"] = error
		printerr("godot sample: " + error)
	if out != "":
		var file := FileAccess.open(out, FileAccess.WRITE)
		if file == null:
			printerr("godot sample: cannot write " + out)
			return 4
		file.store_string(JSON.stringify(payload) + "\n")
		file.close()
	return code
