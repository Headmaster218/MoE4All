// Optional second list: bounded CPU RAM. GPU chooses every RAM victim and I/O
// destination. CPU-only source jobs encode the exact slot in their otherwise
// unused final word; no extra mailbox round trip is needed.
const uint RAM_MAGIC=0x52414d31u, RAM_JOB=0x80000000u;
const uint RAM_FILL=0x40000000u, RAM_SLOT_MASK=0x3fffffffu;
uint ram_root() { return address_base+slot_count; }
bool ram_enabled() {
    uint b=ram_root();
    return uint(nodes.length())>b+1u && nodes[b].x==RAM_MAGIC;
}
uint ram_pool(uint pool) { return nodes[ram_root()].w+pool*3u; }
uint ram_slots() { return nodes[ram_root()+1u].x; }
uint ram_map() { return nodes[ram_root()+1u].y; }

bool ram_valid_pool(uint role, uint requests) {
    if (requests==0u) return true;
    if (!ram_enabled()) return true;
    uint pool=pool_info[role].x, pn=ram_pool(pool);
    uvec4 root=nodes[ram_root()], geom=nodes[ram_root()+1u];
    if (root.y!=pool_count || root.z>uint(overlay.length())
        || root.w!=ram_root()+2u || geom.x!=root.w+pool_count*3u
        || geom.y!=geom.x+geom.z || geom.y>uint(nodes.length())
        || root.z>uint(nodes.length())-geom.y) return false;
    uint map_end=geom.y+root.z;
    if (geom.w==0u ? map_end!=uint(nodes.length())
        : (geom.w!=map_end || uint(nodes.length())-map_end!=geom.z)) return false;
    uvec4 list=nodes[pn], limits=nodes[pn+1u], stats=nodes[pn+2u];
    if(limits.z!=0u){
        uvec4 bounds=jobs[jobs[limits.z+1u].x+pool*2u+1u];
        if(requests>bounds.x || requests>bounds.z)return false;
    }
    if (list.w!=limits.y || limits.x>geom.z || limits.y>geom.z-limits.x) return false;
    for (uint c=0u;c<3u;++c) {
        uint s=list[c];
        if (s!=NONE && (s<limits.x || s-limits.x>=limits.y)) return false;
    }
    for (uint r=0u;r<3u;++r) {
        if (pool_info[r].x!=pool || linked_role_writer[r]==0u) continue;
        for (uint i=0u;i<p.count;++i) {
            uint q=r*p.count+i;
            if (firsts[i]!=i || linked_miss[q]==0u) continue;
            uint block=block_base(r)+ids[i]; uvec4 e=nodes[geom.y+block];
            if (e.y==FREE) { if (e.x!=NONE) return false; continue; }
            if (e.y!=READY || e.x<limits.x || e.x-limits.x>=limits.y) return false;
            uvec4 slot=nodes[geom.x+e.x];
            if (slot.z!=block || slot.w!=READY) return false;
        }
    }
    return requests<=NONE-stats.x && requests<=NONE-stats.y && requests<=NONE-stats.z;
}

void ram_unlink(uint s, inout uvec4 list) {
    uvec2 link=nodes[ram_slots()+s].xy;
    if (link.x==NONE) list.x=link.y; else nodes[ram_slots()+link.x].y=link.y;
    if (link.y==NONE) list.y=link.x; else nodes[ram_slots()+link.y].x=link.x;
}
void ram_append(uint s, inout uvec4 list) {
    nodes[ram_slots()+s].xy=uvec2(list.y,NONE);
    if (list.y==NONE) list.x=s; else nodes[ram_slots()+list.y].y=s;
    list.y=s;
}

uint ram_touch_hits(uint pool) {
    if (!ram_enabled()) return 0u;
    uint pn=ram_pool(pool); uvec4 list=nodes[pn];
    if (list.w==0u) return 0u;
    uint hits=0u;
    for (uint r=0u;r<3u;++r) {
        if (pool_info[r].x!=pool || linked_role_writer[r]==0u) continue;
        for (uint i=0u;i<p.count;++i) {
            uint q=r*p.count+i;
            if (firsts[i]!=i || linked_miss[q]==0u) continue;
            uvec4 e=nodes[ram_map()+block_base(r)+ids[i]];
            if (e.y==READY) {
                ++hits;
                if (e.x!=list.y) { ram_unlink(e.x,list); ram_append(e.x,list); }
            }
        }
    }
    nodes[pn]=list;
    return list.w-hits;
}

uint ram_assignment(uint block, uint pool, inout uint admission_budget, uint fallback_word) {
    if (!ram_enabled()) return fallback_word;
    uint pn=ram_pool(pool); uvec4 list=nodes[pn];
    if (list.w==0u) return fallback_word; // zero-slot SSD-through has no second list
    uint map=ram_map()+block, s=nodes[map].x;
    uvec4 stats=nodes[pn+2u];
    if (nodes[map].y==READY) { ++stats.x; nodes[pn+2u]=stats; return RAM_JOB|s; }
    ++stats.y;
    if (admission_budget==0u) {
        // Preserve requested RAM hits and earlier fills. Only overflow streams;
        // a tiny cache still admits as many new blocks as it can safely retain.
        nodes[pn+2u]=stats;
        return RAM_JOB|RAM_FILL|RAM_SLOT_MASK;
    }
    --admission_budget;
    if (list.z!=NONE) { s=list.z; list.z=nodes[ram_slots()+s].y; }
    else {
        s=list.x; uint old=nodes[ram_slots()+s].z;
        ram_unlink(s,list); nodes[ram_map()+old]=uvec4(NONE,0u,0u,0u); ++stats.z;
    }
    nodes[ram_slots()+s].zw=uvec2(block,COPYING);
    ram_append(s,list);
    nodes[map]=uvec4(s,COPYING,0u,0u);
    nodes[pn]=list; nodes[pn+2u]=stats;
    return RAM_JOB|RAM_FILL|s;
}

// The immutable address table describes RAM slots, not blocks. Only a Ready mapping may
// select one; file fills and unimported slots retain the existing CPU I/O protocol.
uvec2 ram_source_address(uint block, uint pool, uint bytes) {
    if (!ram_enabled()) return uvec2(0u);
    uvec4 root=nodes[ram_root()], geom=nodes[ram_root()+1u];
    uint count=uint(nodes.length());
    if (block>=root.z || geom.y>count || block>=count-geom.y
        || geom.w==0u || geom.w>count || geom.z>count-geom.w) return uvec2(0u);
    uvec4 entry=nodes[geom.y+block];
    if (entry.y!=READY || entry.x>=geom.z) return uvec2(0u);
    uvec4 source=nodes[geom.w+entry.x];
    if (source.z!=bytes || source.w!=pool || !valid_span(source.xy,bytes)) return uvec2(0u);
    return source.xy;
}
