"""Apply only to private Stage E copies of sd.cpp 984eb06 and ggml ccb88f8."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("src",type=Path)
args=p.parse_args()
root=args.src
ggml=root/"ggml/src"

def edit(path, needle, replacement):
    text=path.read_text()
    if replacement in text:
        return
    if text.count(needle)!=1:
        raise ValueError(f"{path}: source anchor count {text.count(needle)}")
    path.write_text(text.replace(needle,replacement))

# Termux clang targets API 24. POSIX allocation pairs with the existing std::free.
edit(ggml/"ggml-vulkan/ggml-vulkan-buffers.cpp", "    return std::aligned_alloc(align, size);",
     """    void *ptr = nullptr;
    return posix_memalign(&ptr, align, size) == 0 ? ptr : nullptr;""")

main=root/"examples/cli/main.cpp"
edit(main,"#include <stdio.h>","#include <stdio.h>\n#include <chrono>\n#include <sys/resource.h>")
anchor="        SDCtxPtr sd_ctx(new_sd_ctx(&sd_ctx_params));"
edit(main,anchor,"        auto setup_start = std::chrono::steady_clock::now();\n"+anchor+r'''
        fprintf(stderr,"E_SETUP context_ms=%.3f ok=%d\n",
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-setup_start).count(),
            int(sd_ctx != nullptr));''')
anchor="            generate_image(sd_ctx.get(), &img_gen_params, &generated);"
edit(main,anchor,anchor+r'''
            rusage peak{};
            if (!getrusage(RUSAGE_SELF,&peak)) fprintf(stderr,"E_RSS maxrss_kib=%ld\n",(long)peak.ru_maxrss);''')

# Log from the selected backend implementation itself, including scheduler splits.
for kind,folder in (("vk","vulkan"),("cpu","cpu"),("opencl","opencl")):
    path=ggml/f"ggml-{folder}/ggml-{folder}.cpp"
    line=next(l for l in path.read_text().splitlines() if f" ggml_backend_{kind}_graph_compute(ggml_backend_t backend," in l)
    edit(path,line,line+r'''
    if (getenv("ANIMA_GPU_TRACE")) {
        int mm=0, attention=0;
        long long largest=0;
        int64_t m=0,n=0,k=0;
        for(int i=0;i<ggml_graph_n_nodes(cgraph);++i) {
            auto * op = ggml_graph_node(cgraph,i);
            if (!(op->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            if (op->op==GGML_OP_FLASH_ATTN_EXT) ++attention;
            if (op->op!=GGML_OP_MUL_MAT) continue;
            ++mm;
            const auto sz=op->ne[0]*op->ne[1]*op->src[0]->ne[0];
            if (sz>largest) {
                largest=sz;
                m=op->ne[1]; n=op->ne[0]; k=op->src[0]->ne[0];
            }
        }
        fprintf(stderr,"E_GRAPH backend=%s nodes=%d matmul=%d flash=%d max_mnk=%lld,%lld,%lld\n",
            ggml_backend_name(backend),ggml_graph_n_nodes(cgraph),mm,attention,
            (long long)m,(long long)n,(long long)k);
    }''')
path=root/"src/model/adapter/lora.hpp"
anchor='            scale_value *= multiplier;\n\n            auto curr_updown = ggml_ext_merge_lora'
edit(path,anchor,anchor.replace('            auto curr_updown',r'''            if (getenv("ANIMA_GPU_TRACE") && lora_up_name.find("final_layer") != std::string::npos) {
                fprintf(stderr,"E_LORA up=%s down=%s alpha=%s rank=%lld scale=%g multiplier=%g\n",
                        lora_up_name.c_str(),lora_down_name.c_str(),alpha_name.c_str(),
                        (long long)rank,scale_value,multiplier);
            }
            auto curr_updown'''))
# Only Anima. The generic Kohya conversion has split these compound layer names.
anchor='std::string convert_other_dit_to_original_anima(std::string name) {'
edit(root/"src/name_conversion.cpp",anchor,anchor+'''
    static const std::vector<std::pair<std::string, std::string>> anima_names = {
        {"adaln.modulation.self_attn.", "adaln_modulation_self_attn."},
        {"adaln.modulation.cross_attn.", "adaln_modulation_cross_attn."},
        {"adaln.modulation.mlp.", "adaln_modulation_mlp."},
        {"final.layer.linear.", "final_layer.linear."},
    };
    replace_with_name_map(name, anima_names);''')

# Report the full set used to construct the graph, including runtime factors.
anchor="            lora_model.model->stat();"
edit(root/"src/pipeline/diffusion_engine.cpp",anchor,anchor+r'''
            if (getenv("ANIMA_GPU_TRACE")) {
                const auto& model = *lora_model.model;
                fprintf(stderr,"E_COVERAGE total=%zu used=%zu skipped=%zu multiplier=%.8g\n",
                    model.lora_tensors.size(),model.applied_lora_tensors.size(),
                    model.skipped_incompatible_lora_tensors.size(),model.multiplier);
                for (const auto& name : model.applied_lora_tensors) {
                    fprintf(stderr,"E_APPLIED %s\n",name.c_str());
                }
            }''')
# The A825 has no cooperative matrix path. Avoid building unrelated cooperative shader variants.
path=ggml/"ggml-vulkan/CMakeLists.txt"
anchor="function(test_shader_extension_support EXTENSION_NAME TEST_SHADER_FILE RESULT_VARIABLE)"
edit(path,anchor,anchor+'''
    if(EXTENSION_NAME MATCHES "cooperative_matrix|bfloat16|float_e2m1|float_e4m3")
        set(${RESULT_VARIABLE} OFF PARENT_SCOPE)
        return()
    endif()''')
