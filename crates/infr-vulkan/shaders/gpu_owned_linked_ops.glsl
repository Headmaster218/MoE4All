void unlink_slot(uint s, inout uint head, inout uint tail) {
    uvec2 link = nodes[slot_base+s].xy;
    if (link.x == NONE) head = link.y;
    else nodes[slot_base+link.x].y = link.y;
    if (link.y == NONE) tail = link.x;
    else nodes[slot_base+link.y].x = link.x;
}
void append_slot(uint s, inout uint head, inout uint tail) {
    nodes[slot_base+s].xy = uvec2(tail, NONE);
    if (tail == NONE) head = s;
    else nodes[slot_base+tail].y = s;
    tail = s;
}
