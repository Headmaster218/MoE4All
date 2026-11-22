// v5 owner: intrusive cold-head / hot-tail doubly linked lists.
// One writer per size pool. Router/FFN/copy ABI is unchanged. No FIFO or clock scan.
// Previous FIFO format remains available only for explicit diagnostic comparison.
// Seed/ownership handoff certifies full topology; the hot path checks used bounds.
// Slot.xy = {prev,next}; slot.zw = {block,state}. Pool = {head,tail,free,capacity}.
#if LINKED_VARIANT >= 9
#define LINKED_FUSED_GATHER
#endif

shared uint linked_miss[JOB_CAPACITY];
shared uint linked_job[JOB_CAPACITY];
shared uint linked_role_writer[3];
shared uint linked_pool_roles[3];
shared uint linked_pool_count;
shared uint linked_role_pool[3];
shared uint linked_touches[3], linked_missing[3], linked_evictions[3];

uint pool_node(uint pool) { return pool_base + pool * 2u; }
uint tape_base(uint r) { return r == 0u ? p.gate_base : (r == 1u ? p.up_base : p.down_base); }
uint block_base(uint r) { return r == 0u ? p.role_block_base0 : (r == 1u ? p.role_block_base1 : p.role_block_base2); }
bool span_fits(uint base, uint n, uint length) { return base <= length && n <= length-base; }
bool present(uvec2 a) { return any(notEqual(a, uvec2(0u))); }
bool valid_span(uvec2 a, uint bytes) {
    return present(a) && !all(equal(a, uvec2(NONE))) && bytes != 0u
        && ((a.x | bytes) & 15u) == 0u && (a.y != NONE || a.x <= NONE-(bytes-1u));
}
bool local_slot(uint s, uint role) {
    uint first = pool_info[role].z, n = pool_info[role].w;
    return s >= first && s < slot_count && s-first < n;
}
void finish(uint base, uint status) {
    reached = p.ordinal+1u;
    hit_run = uint(status == 1u || status == 4u || status == 5u);
#ifdef COPY_OVERLAP
    if (status == 4u || status == 5u) {
        miss_jobs[p.ordinal*4u] = status == 4u ? job_count : 0u;
        miss_jobs[p.ordinal*4u+1u] = job_count != cpu_jobs ? p.copy_groups : 0u;
    }
#endif
    if (status == 3u || status == 5u) { run = 0u; stopped = p.ordinal; }
    if (status == 3u) invalid = 1u;
    if (status == 1u || status == 4u || status == 5u) {
        journal[base+COUNT_WORD+1u] = nodes[0].w;
        journal[base+COUNT_WORD+2u] = nodes[1].x;
    }
    journal[base+STATUS_WORD] = status;
    if (p.immutable_predicates != 0u) {
        predicates[p.ordinal*2u] = run;
        predicates[p.ordinal*2u+1u] = hit_run;
    }
}
void reject(uint base, uint reason) { journal[base+COUNT_WORD] = reason; finish(base, 3u); }
void initialize() {
    work_valid = 0u; work_invalid = 0u; work_missing = 0u;
    miss_count = 0u; job_count = 0u; cpu_jobs = 0u;
    hit_run = 0u;
    bool jvalid = p.ordinal < uint(journal.length())/JOURNAL_WORDS;
    bool mvalid = true;
    bool pvalid = p.immutable_predicates == 0u || p.ordinal < uint(predicates.length())/2u;
#ifdef COPY_OVERLAP
    mvalid = p.ordinal < uint(miss_jobs.length())/4u;
    if (mvalid) {
        miss_jobs[p.ordinal*4u] = 0u; miss_jobs[p.ordinal*4u+1u] = 0u;
        miss_jobs[p.ordinal*4u+2u] = 1u; miss_jobs[p.ordinal*4u+3u] = 1u;
    }
#endif
    if (jvalid) {
        uint base = p.ordinal*JOURNAL_WORDS;
        journal[base+STATUS_WORD] = 0u;
        journal[base+COUNT_WORD] = 0u;
        journal[base+COUNT_WORD+1u] = 0u;
        journal[base+COUNT_WORD+2u] = 0u;
    }
    if (p.immutable_predicates != 0u && pvalid) {
        predicates[p.ordinal*2u] = 0u; predicates[p.ordinal*2u+1u] = 0u;
    }
    if (run == 0u) return;
    if (!jvalid || !mvalid || !pvalid) {
        run = 0u; invalid = 1u; stopped = p.ordinal; reached = p.ordinal+1u;
        if (jvalid) reject(p.ordinal*JOURNAL_WORDS, 1u);
        return;
    }
    uint rows = p.used != 0u ? p.count/p.used : 0u;
    bool dimensions = p.count > 0u && p.count <= MAX_ROUTED && p.used > 0u && p.used <= 16u
        && rows <= INFR_MAX_DECODE_ROWS && p.count == rows*p.used && p.experts > 0u
        && p.count+rows*2u <= uint(ids.length()) && p.copy_groups > 0u && p.copy_groups <= 8u
        && p.pool_start0 <= 1u && invalid == 0u && nodes.length() >= 3;
    if (!dimensions || nodes[0].x != 5u) { reject(p.ordinal*JOURNAL_WORDS, 2u); return; }
    pool_count = nodes[0].y; slot_count = nodes[0].z;
    pool_base = nodes[1].y; slot_base = nodes[1].z; address_base = nodes[1].w;
    bool certified=false;
#if LINKED_VARIANT >= 10
    // The entry/handoff validator must certify immutable geometry and keep its
    // resource lease alive. No layer can change layout while this tag is used.
    certified=p.pool_count1==0x4c525531u;
#endif
    if (!certified && (pool_count == 0u || pool_base < 3u || pool_count > (uint(nodes.length())-3u)/2u
        || !span_fits(pool_base, pool_count*2u, uint(nodes.length()))
        || slot_base != pool_base+pool_count*2u || !span_fits(slot_base, slot_count, uint(nodes.length()))
        || address_base != slot_base+slot_count || !span_fits(address_base,slot_count,uint(nodes.length()))
        || (uint(nodes.length()) != address_base+slot_count
            && (uint(nodes.length()) < address_base+slot_count+2u
                || nodes[address_base+slot_count].x != 0x52414d31u)))) {
        reject(p.ordinal*JOURNAL_WORDS, 2u); return;
    }
    request_count = 3u*p.count;
    linked_pool_count = 0u;
    for (uint r = 0u; r < 3u; ++r) {
        pool_info[r] = uvec4(p.role_geometry[r*4u], p.role_geometry[r*4u+1u],
                            p.role_geometry[r*4u+2u], p.role_geometry[r*4u+3u]);
        linked_role_writer[r] = 1u;
        linked_touches[r] = 0u; linked_missing[r] = 0u; linked_evictions[r] = 0u;
        uvec4 g = pool_info[r];
        if (!certified && (g.x >= pool_count || g.y == 0u || (g.y & 15u) != 0u
            || g.w == 0u || !span_fits(g.z, g.w, slot_count)
            || !span_fits(block_base(r), p.experts, uint(overlay.length()))
            || !span_fits(block_base(r), p.experts, uint(sources.length()))
            || !span_fits(tape_base(r), p.experts, uint(addresses.length())))) {
            reject(p.ordinal*JOURNAL_WORDS, 2u); return;
        }
        bool unique_pool = true;
        linked_role_pool[r]=linked_pool_count;
        for (uint s = 0u; s < r; ++s) {
            if (g.x == pool_info[s].x) {
                unique_pool = false;
                linked_role_pool[r]=linked_role_pool[s];
                if (any(notEqual(g, pool_info[s]))) { reject(p.ordinal*JOURNAL_WORDS, 2u); return; }
            }
            if (block_base(r) == block_base(s)) {
                if (any(notEqual(g, pool_info[s]))) { reject(p.ordinal*JOURNAL_WORDS, 2u); return; }
                linked_role_writer[r] = 0u;
            } else if (block_base(r) >= block_base(s)
                       ? block_base(r)-block_base(s) < p.experts
                       : block_base(s)-block_base(r) < p.experts) {
                // No partially aliased registered banks in this first candidate.
                reject(p.ordinal*JOURNAL_WORDS, 2u); return;
            }
        }
        if (unique_pool) {
            uvec4 list = nodes[pool_node(g.x)];
            pool_lists[r]=list;
            if (list.w > g.w || (list.x != NONE && !local_slot(list.x,r))
                || (list.y != NONE && !local_slot(list.y,r))
                || (list.z != NONE && !local_slot(list.z,r))
                || ((list.x == NONE) != (list.y == NONE))) {
                reject(p.ordinal*JOURNAL_WORDS, 2u); return;
            }
            linked_pool_roles[linked_pool_count++] = r;
        }
    }
    work_valid = 1u;
}
void initialize_hit_prefix() { initialize(); }

#include "gpu_owned_linked_ops.glsl"
#include "gpu_owned_linked_ram.glsl"
#if LINKED_VARIANT >= 3
#include "gpu_owned_linked_batch.glsl"
#endif

void update_pool(uint leader, bool skip_hits) {
    uint r0 = linked_pool_roles[leader], pool = pool_info[r0].x;
    uint pn = pool_node(pool);
    uvec4 list = nodes[pn];
    uint head = list.x, tail = list.y, free_head = list.z, evictions = 0u;
    uint ram_budget=job_count!=0u?ram_touch_hits(pool):0u;
#ifdef LINKED_FUSED_GATHER
    if (skip_hits && linked_count[leader]!=0u) {
        head=linked_head[leader]==NONE?linked_order[linked_base[leader]]:linked_head[leader];
        tail=linked_order[linked_base[leader]+linked_count[leader]-1u];
    }
#endif
    // Promote the complete known-hit set before selecting ANY victim in this pool.
    // A capacity-certified request union is therefore protected by position alone.
    for (uint r = 0u; r < 3u; ++r) {
        if (skip_hits) break;
        if (pool_info[r].x != pool || linked_role_writer[r] == 0u) continue;
        for (uint i = 0u; i < p.count; ++i) {
            uint q = r*p.count+i;
            if (lasts[i] != i || linked_miss[q] != 0u) continue;
            uint s = placements[q];
            if (s != tail) { unlink_slot(s,head,tail); append_slot(s,head,tail); }
#ifdef LINKED_FUSED_GATHER
            nodes[slot_base+s].w=READY;
#endif
        }
    }
    for (uint r = 0u; r < 3u; ++r) {
        if (job_count == 0u) break;
        if (pool_info[r].x != pool || linked_role_writer[r] == 0u) continue;
        for (uint i = 0u; i < p.count; ++i) {
            uint q = r*p.count+i;
            if (firsts[i] != i || linked_miss[q] == 0u) continue;
            uint s, old_block=NONE;
            if (free_head != NONE) {
                s = free_head;
                free_head = nodes[slot_base+s].y;
            } else {
                s = head;
                old_block = nodes[slot_base+s].z;
                unlink_slot(s,head,tail);
                overlay[old_block] = uvec4(0u,0u,0u,NONE);
                ++evictions;
            }
            uint block = block_base(r)+ids[i];
            uvec2 dst = nodes[address_base+s].xy;
            nodes[slot_base+s].zw = uvec2(block,COPYING);
            append_slot(s,head,tail);
            overlay[block] = uvec4(dst,COPYING,s);
            uint j = (p.ordinal*JOB_CAPACITY+linked_job[q])*2u;
            uvec4 src = sources[block];
            uint assignment=ram_assignment(block,pool,ram_budget,tape_base(r)+ids[i]);
            if (!present(src.xy)) src.xy=ram_source_address(block,pool,src.z);
            jobs[j] = uvec4(src.xy,dst);
            jobs[j+1u] = uvec4(src.z,block,s,assignment);
            if (ram_enabled()) {
                uint exchange=nodes[ram_pool(pool)+1u].z;
                if (exchange!=0u) {
                    uint at=jobs[exchange+1u].z+(p.ordinal*JOB_CAPACITY+linked_job[q])*2u;
                    jobs[at]=uvec4(old_block,s,NONE,0u);
                    jobs[at+1u]=uvec4(NONE,NONE,s,pool);
                }
            }
        }
    }
    nodes[pn] = uvec4(head,tail,free_head,list.w);
    uvec4 stats = nodes[pn+1u];
    uint touches = 0u, missing = 0u;
    for (uint r = 0u; r < 3u; ++r) {
        if (pool_info[r].x != pool) continue;
        touches += p.count; missing += linked_missing[r];
    }
    stats.xyz += uvec3(touches-missing,missing,evictions);
    nodes[pn+1u] = stats;
}

void execute_owner(bool prefix_ready) {
    uint lane = gl_LocalInvocationIndex;
    if (work_valid == 0u) return;
#ifdef LINKED_FUSED_GATHER
    for (uint j=lane;j<linked_pool_count;j+=gl_WorkGroupSize.x) {
        uint r0=linked_pool_roles[j], pool=pool_info[r0].x, roles=0u;
        for (uint r=0u;r<3u;++r)
            roles+=uint(pool_info[r].x==pool && linked_role_writer[r]!=0u);
        linked_base[j]=j*JOB_CAPACITY;
        linked_count[j]=roles*route_unique_ids;
        linked_head[j]=pool_lists[r0].x; linked_tail[j]=pool_lists[r0].y;
    }
#endif
    for (uint q = lane; q < request_count; q += gl_WorkGroupSize.x) {
        uint r = q/p.count, i = q%p.count, id = ids[i];
        linked_miss[q] = 0u; linked_job[q] = NONE;
#ifdef LINKED_FUSED_GATHER
        linked_rank[q]=NONE;
#endif
        if (id >= p.experts) { atomicOr(work_invalid,1u); continue; }
        uint block = block_base(r)+id;
        uvec4 e = overlay[block];
        source_values[q] = e; placements[q] = e.w;
        uvec4 source;
#if LINKED_VARIANT >= 3
        source = e.z == FREE ? sources[block] : uvec4(0u,0u,pool_info[r].y,pool_info[r].x);
#else
        source = sources[block];
#endif
        if (source.z != pool_info[r].y || source.w != pool_info[r].x
            || (present(source.xy) && !valid_span(source.xy,source.z))) {
            atomicOr(work_invalid,1u); continue;
        }
        if (e.z == FREE && p.pool_start0 == 0u) {
#if LINKED_VARIANT >= 13
            // The validated source is already in a register in this parallel gather.
            // Keep its CPU-service bit instead of rereading sources serially in lane0.
            bool cpu_source = !present(source.xy)
                && !present(ram_source_address(block,pool_info[r].x,source.z));
            linked_miss[q] = 1u | (cpu_source ? 2u : 0u);
#else
            linked_miss[q] = 1u;
#endif
            atomicOr(work_missing,1u);
            continue;
        }
        // Recovery may reuse an assignment only after payload completion was
        // published. COPYING still owns a destination, not readable expert bytes.
        if (e.z != READY || !local_slot(e.w,r)) {
            atomicOr(work_invalid,1u); continue;
        }
        uvec4 physical = nodes[address_base+e.w], slot = nodes[slot_base+e.w];
#ifdef LINKED_FUSED_GATHER
        slot.w &= 0x7fffffffu;
#endif
        if (physical.z != pool_info[r].x || physical.w != e.w-pool_info[r].z
            || !valid_span(physical.xy,source.z) || any(notEqual(physical.xy,e.xy))
            || slot.z != block || slot.w != e.z
            || (slot.x != NONE && !local_slot(slot.x,r))
            || (slot.y != NONE && !local_slot(slot.y,r))) { atomicOr(work_invalid,1u); continue; }
#ifdef LINKED_FUSED_GATHER
        if (p.pool_start0==0u && lasts[i]==i && linked_role_writer[r]!=0u) {
            uint prior=0u,rank=i;
            for (uint s=0u;s<r;++s)
                prior+=uint(pool_info[s].x==pool_info[r].x && linked_role_writer[s]!=0u);
            if (route_unique_ids!=p.count) {
                rank=0u;
                for (uint j=0u;j<i;++j) rank+=uint(lasts[j]==j);
            }
            rank+=prior*route_unique_ids;
            linked_rank[q]=rank;
            linked_order[linked_role_pool[r]*JOB_CAPACITY+rank]=e.w;
            nodes[slot_base+e.w].w=READY|0x80000000u;
        }
#endif
    }
#ifdef LINKED_FUSED_GATHER
    memoryBarrierBuffer();
#endif
    barrier();
    if (lane == 0u && work_invalid == 0u) {
        job_count = 0u; cpu_jobs = 0u; miss_count = 0u;
#if LINKED_VARIANT >= 6
        if (work_missing == 0u) {
            for (uint r=0u;r<3u;++r)
                linked_touches[r]=linked_role_writer[r]!=0u?route_unique_ids:0u;
        } else
#endif
        {
        for (uint r = 0u; r < 3u; ++r) {
            for (uint i = 0u; i < p.count; ++i) {
                uint q = r*p.count+i;
                if (linked_role_writer[r] == 0u) continue;
                if (firsts[i] == i) ++linked_touches[r];
                if (linked_miss[q] != 0u) {
                    if (firsts[i] == i) {
                        ++miss_count; ++linked_missing[r];
                        linked_job[q] = job_count++;
#if LINKED_VARIANT >= 13
                        if ((linked_miss[q] & 2u) != 0u) ++cpu_jobs;
#else
                        uvec4 source=sources[block_base(r)+ids[i]];
                        if (!present(source.xy)
                            && !present(ram_source_address(block_base(r)+ids[i],pool_info[r].x,source.z))) ++cpu_jobs;
#endif
                    }
                }
            }
        }
        }
        for (uint j = 0u; j < linked_pool_count; ++j) {
            uint r0 = linked_pool_roles[j], n = 0u, touches = 0u, missing = 0u;
            for (uint r = 0u; r < 3u; ++r) {
                if (pool_info[r].x != pool_info[r0].x) continue;
                n += linked_touches[r];
                touches += p.count;
                missing += linked_missing[r];
            }
            uint pn = pool_node(pool_info[r0].x);
            uvec4 stats = nodes[pn+1u];
            if (n > nodes[pn].w || touches-missing > NONE-stats.x
                || missing > NONE-stats.y || missing > NONE-stats.z
                || !ram_valid_pool(r0,missing)) work_invalid = 1u;
        }
        if (request_count-miss_count > NONE-nodes[2].x || miss_count > NONE-nodes[2].y)
            work_invalid = 1u;
    }
    barrier();
    if (work_invalid != 0u) {
#ifdef LINKED_FUSED_GATHER
        for (uint q=lane;q<request_count;q+=gl_WorkGroupSize.x)
            if (linked_rank[q]!=NONE) nodes[slot_base+placements[q]].w=READY;
        memoryBarrierBuffer(); barrier();
#endif
        if (lane == 0u) reject(p.ordinal*JOURNAL_WORDS,3u);
        return;
    }
    if (p.pool_start0 == 0u) {
#if LINKED_VARIANT >= 3
        bool batch_hits = (LINKED_VARIANT == 3 || LINKED_VARIANT >= 6) ? job_count == 0u : true;
#if LINKED_VARIANT == 8
        batch_hits = false;
#endif
#if LINKED_VARIANT >= 11
        // Preserve the exact hit order before victim selection, including mixed requests.
        // Miss admission remains one writer per pool; ready hits need not walk it serially.
        if (job_count != 0u && gl_NumSubgroups <=16u) {
            compact_ready_hits(); batch_hits = true;
        }
#endif
        if (batch_hits) promote_hits_batch();
        if (gl_SubgroupInvocationID == 0u)
            for (uint j = gl_SubgroupID; j < linked_pool_count; j += gl_NumSubgroups)
                update_pool(j,batch_hits);
#else
#if LINKED_VARIANT == 0
        if (lane == 0u) for (uint j = 0u; j < linked_pool_count; ++j) update_pool(j,false);
#elif LINKED_VARIANT == 1
        if (lane < linked_pool_count) update_pool(lane,false);
#else
        if (gl_SubgroupInvocationID == 0u)
            for (uint j = gl_SubgroupID; j < linked_pool_count; j += gl_NumSubgroups) update_pool(j,false);
#endif
#endif
    }
    memoryBarrierBuffer();
    barrier();
    // Publish the original hit/miss split. Recovery reuses all prior placements;
    // it neither reroutes nor touches the list a second time.
    for (uint i = lane; i < p.count; i += gl_WorkGroupSize.x) {
        uint id = ids[i];
        for (uint r = 0u; r < 3u; ++r)
            if (firsts[i] == i) addresses[tape_base(r)+id] = overlay[block_base(r)+id].xy;
        journal[p.ordinal*JOURNAL_WORDS+i] = id;
    }
    uint rows = p.count/p.used, mask = (1u << p.used)-1u;
    for (uint row = lane; row < rows; row += gl_WorkGroupSize.x) {
        uint hits = 0u;
        for (uint k = 0u; k < p.used; ++k) {
            uint i = row*p.used+k;
            if ((linked_miss[i] | linked_miss[p.count+i] | linked_miss[2u*p.count+i]) == 0u)
                hits |= 1u << k;
        }
        journal[p.ordinal*JOURNAL_WORDS+MASK_WORD+row] = hits;
#ifdef COPY_OVERLAP
        ids[p.count+row] = hits | p.shared_mask;
        ids[p.count+rows+row] = mask ^ hits;
#else
        ids[p.count+row] = (cpu_jobs!=0u?hits:mask) | p.shared_mask;
        ids[p.count+rows+row] = 0u;
#endif
    }
    if (lane == 0u) {
        if (p.pool_start0 == 0u) nodes[2].xy += uvec2(request_count-miss_count,miss_count);
        journal[p.ordinal*JOURNAL_WORDS+COUNT_WORD] = job_count;
        finish(p.ordinal*JOURNAL_WORDS, job_count == 0u ? 1u : (cpu_jobs == 0u ? 4u : 5u));
    }
}
