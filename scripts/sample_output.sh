#!/bin/sh

sample_default_output() {
    sample_project=$1
    shift

    sample_options=1
    sample_skip=0
    for sample_arg do
        if [ "$sample_skip" -eq 1 ]; then
            sample_skip=0
            continue
        fi
        if [ "$sample_options" -eq 1 ]; then
            case "$sample_arg" in
                --output|-o) return 0 ;;
                --levels|--backend) sample_skip=1 ;;
                --) sample_options=0 ;;
            esac
        fi
    done

    sample_data=$(CDPATH= cd -- "$sample_project/data" && pwd -P)
    sample_scene=
    sample_options=1
    sample_skip=0
    for sample_arg do
        if [ "$sample_skip" -eq 1 ]; then
            sample_skip=0
            continue
        fi
        if [ "$sample_options" -eq 1 ]; then
            case "$sample_arg" in
                --) sample_options=0; continue ;;
                --levels|--backend) sample_skip=1; continue ;;
                -*) echo "Cannot infer output with option $sample_arg; specify --output." >&2; return 1 ;;
            esac
        fi
        if [ -d "$sample_arg" ]; then
            sample_dir=$sample_arg
        elif [ -f "$sample_arg" ]; then
            sample_dir=$(dirname -- "$sample_arg")
        else
            echo "Input does not exist: $sample_arg" >&2
            return 1
        fi
        sample_dir=$(CDPATH= cd -- "$sample_dir" && pwd -P)
        if [ "$(dirname -- "$sample_dir")" != "$sample_data" ]; then
            echo "Cannot infer a scene for $sample_arg; specify --output." >&2
            return 1
        fi
        sample_name=$(basename -- "$sample_dir")
        if [ -n "$sample_scene" ] && [ "$sample_scene" != "$sample_name" ]; then
            echo "Inputs span multiple scenes; specify --output." >&2
            return 1
        fi
        sample_scene=$sample_name
    done
    if [ "$sample_skip" -eq 1 ]; then
        echo "Missing option value; specify --output or a valid option value." >&2
        return 1
    fi
    if [ -z "$sample_scene" ]; then
        echo "At least one input image is required." >&2
        return 1
    fi
    printf '%s/output/%s_fused.png\n' "$sample_project" "$sample_scene"
}
