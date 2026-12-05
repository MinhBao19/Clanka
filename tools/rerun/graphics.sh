# Source this before spawning a Rerun Viewer.
configure_rerun_graphics() {
    if [[ -n ${WGPU_BACKEND:-} ]]; then
        return
    fi

    local node features
    local -a render_nodes=(/sys/class/drm/renderD*)
    # Leave the viewer's normal renderer on physical GPUs and Venus-capable VMs.
    # A single Virtio render node advertising VirGL but no blob/context support
    # is the legacy OpenGL path. Mesa can render the float target needed by
    # wgpu, but its core profile does not advertise the extension wgpu checks.
    if (( ${#render_nodes[@]} == 1 )); then
        for node in "${render_nodes[0]}"/device/virtio*/features; do
            if [[ -r "$node" ]] && read -r features < "$node" && [[ "$features" == 1??00* ]]; then
                export WGPU_BACKEND=gl
                export MESA_EXTENSION_OVERRIDE="${MESA_EXTENSION_OVERRIDE:-+GL_ARB_color_buffer_float}"
                return
            fi
        done
    fi
}

configure_rerun_graphics
