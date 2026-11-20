// Remove contiguous runs of requested hits in parallel, then append their known
// order with independent stores. Only run boundaries change unselected nodes.
// Each scalar neighbor field has one writer; selected links remain immutable
// until every run walker completes. No atomics on the linked list itself.
shared uint linked_order[3u*JOB_CAPACITY], linked_rank[JOB_CAPACITY];
shared uint linked_head[3], linked_tail[3], linked_base[3], linked_count[3];
#if LINKED_VARIANT == 4 || LINKED_VARIANT == 7
shared uint linked_selected[1024];
#endif

uint batch_pool(uint role) {
    for (uint j=0u;j<linked_pool_count;++j)
        if (pool_info[linked_pool_roles[j]].x == pool_info[role].x) return j;
    return NONE;
}
bool batch_selected(uint s) {
    if (s == NONE) return false;
#if LINKED_VARIANT == 3 || LINKED_VARIANT == 6 || defined(LINKED_FUSED_GATHER)
    return (nodes[slot_base+s].w & 0x80000000u) != 0u;
#elif LINKED_VARIANT == 4 || LINKED_VARIANT == 7
    uint at = (s*2654435761u) & 1023u;
    for (uint n=0u;n<1024u;++n) {
        uint value=linked_selected[at];
        if (value == s) return true;
        if (value == NONE) return false;
        at=(at+1u)&1023u;
    }
    return false;
#else
    for (uint q=0u;q<request_count;++q)
        if (linked_rank[q] != NONE && placements[q] == s) return true;
    return false;
#endif
}

#if LINKED_VARIANT >= 11
// At most16 subgroups are needed by WG64/native or the pinned32 route wrappers.
// Keep the extra LDS bounded so the two-row owner still fits16 KiB devices.
shared uvec4 linked_prefix_counts[16];
bool ready_writer(uint q) {
    uint r=q/p.count, i=q%p.count;
    return lasts[i]==i && linked_role_writer[r]!=0u && linked_miss[q]==0u;
}

// Pack the ready last-writers in the same role-major order as update_pool's hit loop.
// All reads are shared metadata already validated by execute_owner; no new buffer/dispatch.
void compact_ready_hits() {
    uint lane=gl_LocalInvocationIndex;
    for (uint j=lane;j<linked_pool_count;j+=gl_WorkGroupSize.x) linked_count[j]=0u;
    barrier();
    for (uint base=0u;base<request_count;base+=gl_WorkGroupSize.x) {
        uint q=base+lane;
        bool live=q<request_count;
        bool ready=live && ready_writer(q);
        uint pool=live?linked_role_pool[q/p.count]:0u;
        uvec3 v=uvec3(uint(ready && pool==0u),uint(ready && pool==1u),uint(ready && pool==2u));
        uvec3 rank=subgroupExclusiveAdd(v), count=subgroupAdd(v);
        if (subgroupElect()) linked_prefix_counts[gl_SubgroupID]=uvec4(count,0u);
        barrier();
        for (uint s=0u;s<gl_SubgroupID;++s) rank+=linked_prefix_counts[s].xyz;
        if (live) linked_rank[q]=NONE;
        if (ready) {
            uint at=linked_count[pool]+rank[pool];
            linked_rank[q]=at;
            linked_order[linked_base[pool]+at]=placements[q];
        }
        barrier();
        if (lane<linked_pool_count) {
            uint n=0u;
            for (uint s=0u;s<gl_NumSubgroups;++s) n+=linked_prefix_counts[s][lane];
            linked_count[lane]+=n;
        }
        barrier();
    }
}
#endif

void promote_hits_batch() {
    uint lane=gl_LocalInvocationIndex;
#ifndef LINKED_FUSED_GATHER
    for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x) linked_rank[q]=NONE;
#if LINKED_VARIANT == 4 || LINKED_VARIANT == 7
    for (uint i=lane;i<1024u;i+=gl_WorkGroupSize.x) linked_selected[i]=NONE;
#endif
#if LINKED_VARIANT >= 6
    // All-hit: the router already produced exact unique count and last-writer
    // flags. Every request computes its own output rank instead of lane0 doing
    // a complete per-pool pass over the routed union.
    for (uint j=lane;j<linked_pool_count;j+=gl_WorkGroupSize.x) {
        uint r0=linked_pool_roles[j], pool=pool_info[r0].x, roles=0u;
        for (uint r=0u;r<3u;++r)
            roles+=uint(pool_info[r].x==pool && linked_role_writer[r]!=0u);
        linked_base[j]=j*JOB_CAPACITY;
        linked_count[j]=roles*route_unique_ids;
        uvec4 list=nodes[pool_node(pool)];
        linked_head[j]=list.x; linked_tail[j]=list.y;
    }
    for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x) {
        uint r=q/p.count,i=q%p.count;
        if (lasts[i]!=i || linked_role_writer[r]==0u) continue;
        uint prior=0u;
        for (uint s=0u;s<r;++s)
            prior+=uint(pool_info[s].x==pool_info[r].x && linked_role_writer[s]!=0u);
        uint rank=i;
        if (route_unique_ids!=p.count) {
            rank=0u;
            for (uint j=0u;j<i;++j) rank+=uint(lasts[j]==j);
        }
        rank+=prior*route_unique_ids;
        uint j=batch_pool(r);
        linked_rank[q]=rank;
        linked_order[j*JOB_CAPACITY+rank]=placements[q];
    }
    barrier();
#else
    barrier();
    if (lane==0u) {
        uint base=0u;
        for (uint j=0u;j<linked_pool_count;++j) {
            uint r0=linked_pool_roles[j], pool=pool_info[r0].x;
            linked_base[j]=base; linked_count[j]=0u;
            uvec4 list=nodes[pool_node(pool)];
            linked_head[j]=list.x; linked_tail[j]=list.y;
            for (uint r=0u;r<3u;++r) {
                if (pool_info[r].x!=pool || linked_role_writer[r]==0u) continue;
                for (uint i=0u;i<p.count;++i) {
                    uint q=r*p.count+i;
                    if (lasts[i]!=i || linked_miss[q]!=0u) continue;
                    linked_rank[q]=linked_count[j]++;
                    linked_order[base++]=placements[q];
                }
            }
        }
    }
    barrier();
#endif
    for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x) {
        if (linked_rank[q]==NONE) continue;
        uint s=placements[q];
#if LINKED_VARIANT == 3 || LINKED_VARIANT == 6
        nodes[slot_base+s].w=READY|0x80000000u;
#elif LINKED_VARIANT == 4 || LINKED_VARIANT == 7
        uint at=(s*2654435761u)&1023u;
        for (uint n=0u;n<1024u;++n) {
            uint old=atomicCompSwap(linked_selected[at],NONE,s);
            if (old==NONE || old==s) break;
            at=(at+1u)&1023u;
        }
#endif
    }
    memoryBarrierBuffer();
    barrier();
#endif
    for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x) {
        if (linked_rank[q]==NONE) continue;
        uint s=placements[q], j=batch_pool(q/p.count);
        uvec2 links=nodes[slot_base+s].xy;
        if (batch_selected(links.x)) continue; // Only the first node of this run writes its boundary.
        uint after=links.y;
        for (uint step=0u;step<request_count && batch_selected(after);++step)
            after=nodes[slot_base+after].y;
        if (links.x==NONE) linked_head[j]=after;
        else nodes[slot_base+links.x].y=after;
        if (after==NONE) linked_tail[j]=links.x;
        else nodes[slot_base+after].x=links.x;
    }
    memoryBarrierBuffer();
    barrier();
    for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x) {
        uint rank=linked_rank[q];
        if (rank==NONE) continue;
        uint s=placements[q], j=batch_pool(q/p.count), base=linked_base[j];
        uint prev=rank==0u?linked_tail[j]:linked_order[base+rank-1u];
        uint next=rank+1u==linked_count[j]?NONE:linked_order[base+rank+1u];
        nodes[slot_base+s].xy=uvec2(prev,next);
#if LINKED_VARIANT == 3 || LINKED_VARIANT == 6 || defined(LINKED_FUSED_GATHER)
        nodes[slot_base+s].w=READY;
#endif
        if (rank==0u && prev!=NONE) nodes[slot_base+prev].y=s;
    }
    memoryBarrierBuffer();
    barrier();
#ifndef LINKED_FUSED_GATHER
    if (lane<linked_pool_count) {
        uint n=linked_count[lane];
        if (n!=0u) {
            uint head=linked_head[lane]==NONE?linked_order[linked_base[lane]]:linked_head[lane];
            uint tail=linked_order[linked_base[lane]+n-1u];
            nodes[pool_node(pool_info[linked_pool_roles[lane]].x)].xy=uvec2(head,tail);
        }
    }
    memoryBarrierBuffer();
    barrier();
#endif
}
