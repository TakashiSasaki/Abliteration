"""Add opt-in CPU FFN-output directional projection to pinned llama.cpp common runtime.

Env: QSTUDY_PROJECTION_DIR contains layer-NN.f32 unit vectors;
QSTUDY_LAYERS is comma-separated layer numbers; QSTUDY_SCALE is finite.
Only for single-request CPU experiments; verify alpha=0 parity before use.
"""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'common/common.cpp';s=p.read_text();s=s.replace('#include "ggml.h"','#include "ggml.h"\n#include "ggml-backend.h"\n#include <array>\n#include <cstdlib>\n#include <cstdio>')
needle='struct llama_context_params common_context_params_to_llama(const common_params & params) {'
code=r'''
namespace {
struct qstudy_projection_state {
    bool enabled = false;
    float scale = 0.0f;
    std::array<std::vector<float>,40> direction;
    qstudy_projection_state() {
        const char * dir = std::getenv("QSTUDY_PROJECTION_DIR");
        if (!dir) return;
        const char * selected = std::getenv("QSTUDY_LAYERS");
        const char * alpha = std::getenv("QSTUDY_SCALE");
        if (!selected || !alpha || !*selected) throw std::runtime_error("missing projection settings");
        char * end = nullptr; scale = std::strtof(alpha,&end);
        if (!end || *end || !std::isfinite(scale)) throw std::runtime_error("invalid projection scale");
        std::stringstream stream(selected); std::string part;
        while (std::getline(stream,part,',')) {
            char * stop = nullptr; long layer = std::strtol(part.c_str(),&stop,10);
            if (part.empty() || !stop || *stop || layer<0 || layer>=40 || !direction[layer].empty()) throw std::runtime_error("invalid projection layer");
            char name[32]; std::snprintf(name,sizeof(name),"layer-%02ld.f32",layer);
            std::ifstream f(std::string(dir)+"/"+name,std::ios::binary|std::ios::ate);
            if (!f || f.tellg()!=std::streampos(2048*sizeof(float))) throw std::runtime_error("invalid direction file");
            f.seekg(0); direction[layer].resize(2048);f.read(reinterpret_cast<char *>(direction[layer].data()),2048*sizeof(float));
            if (!f) throw std::runtime_error("direction read failure");
            double norm=0;for(float v:direction[layer]){if(!std::isfinite(v)) throw std::runtime_error("non-finite direction");norm+=double(v)*v;}
            if (std::abs(norm-1.0)>0.001) throw std::runtime_error("direction must be unit length");
        }
        enabled=true;
    }
};
static bool qstudy_projection_cb(ggml_tensor * t,bool ask,void * ptr) {
    auto & state=*static_cast<qstudy_projection_state *>(ptr);
    int layer=-1;char suffix=0;
    if (std::sscanf(t->name,"ffn_out-%d%c",&layer,&suffix)!=1 || layer<0 || layer>=40 || state.direction[layer].empty()) return false;
    if (ask) return true;
    if (state.scale==0) return true;
    GGML_ASSERT(t->type==GGML_TYPE_F32 && t->ne[0]==2048 && t->ne[2]==1 && t->ne[3]==1 && t->nb[0]==sizeof(float));
    std::vector<unsigned char> bytes(ggml_nbytes(t));ggml_backend_tensor_get(t,bytes.data(),0,bytes.size());
    for(int64_t token=0;token<t->ne[1];++token){
        float * x=reinterpret_cast<float *>(bytes.data()+token*t->nb[1]);
        double dot=0;for(int i=0;i<2048;++i) dot+=double(x[i])*state.direction[layer][i];
        for(int i=0;i<2048;++i) x[i]-=state.scale*float(dot)*state.direction[layer][i];
    }
    ggml_backend_tensor_set(t,bytes.data(),0,bytes.size());return true;
}
}
'''
assert s.count(needle)==1;s=s.replace(needle,code+'\n'+needle)
old='''    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;'''
new=old+'''
    static qstudy_projection_state projection;
    if (projection.enabled) {
        if (params.cb_eval) throw std::runtime_error("projection cannot share eval callback");
        cparams.cb_eval = qstudy_projection_cb;
        cparams.cb_eval_user_data = &projection;
    }'''
assert s.count(old)==1;s=s.replace(old,new);p.write_text(s)
