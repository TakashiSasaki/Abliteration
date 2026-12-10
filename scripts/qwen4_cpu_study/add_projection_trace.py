"""Add optional single-token before/after probe to projection callback."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'common/common.cpp';s=p.read_text()
old='''        double dot=0;for(int i=0;i<2048;++i) dot+=double(x[i])*state.direction[layer][i];
        for(int i=0;i<2048;++i) x[i]-=state.scale*float(dot)*state.direction[layer][i];'''
new='''        const char * trace=std::getenv("QSTUDY_PROJECTION_TRACE");
        const bool save=trace && token==t->ne[1]-1;
        if(save){std::ofstream f(std::string(trace)+".before",std::ios::binary);f.write(reinterpret_cast<const char *>(x),2048*sizeof(float));}
        double dot=0;for(int i=0;i<2048;++i) dot+=double(x[i])*state.direction[layer][i];
        for(int i=0;i<2048;++i) x[i]-=state.scale*float(dot)*state.direction[layer][i];
        if(save){std::ofstream f(std::string(trace)+".after",std::ios::binary);f.write(reinterpret_cast<const char *>(x),2048*sizeof(float));}'''
assert s.count(old)==1;p.write_text(s.replace(old,new))
