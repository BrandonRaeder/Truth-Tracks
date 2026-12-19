"""Preserve mesh data while correcting closed shells and identifying sheets.

The welded topology is diagnostic only. Closed, manifold islands have a defined
outside and may be reoriented. Open/nonmanifold source sheets are rendered with
explicit two-sided materials; their outside is not guessed from a centroid.
"""
import hashlib, struct
import bmesh, numpy as np


def corner_binding(mesh):
    digest=hashlib.sha256()
    layers=list(mesh.uv_layers)
    for face in mesh.polygons:
        corners=[]
        for loop in face.loop_indices:
            vertex=mesh.loops[loop].vertex_index
            values=[float(x) for layer in layers for x in layer.data[loop].uv]
            corners.append(struct.pack('<I',vertex)+struct.pack('<'+'f'*len(values),*values))
        digest.update(struct.pack('<II',face.material_index,len(corners)))
        for value in sorted(corners):digest.update(value)
    return digest.hexdigest()


def prepare_render_surfaces(mesh):
    points=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',points)
    before_binding=corner_binding(mesh);before_faces=len(mesh.polygons)
    diagnostic=bmesh.new();diagnostic.from_mesh(mesh);diagnostic.normal_update()
    tag=diagnostic.faces.layers.int.new('TT_OriginalFaceIndex');normals={}
    for index,face in enumerate(diagnostic.faces):face[tag]=index;normals[index]=face.normal.copy()
    bmesh.ops.remove_doubles(diagnostic,verts=list(diagnostic.verts),dist=1e-6)
    diagnostic.normal_update();pending_faces=set(diagnostic.faces);closed=[];open_material_indices=set();open_count=0
    while pending_faces:
        pending=[next(iter(pending_faces))];faces=set()
        while pending:
            face=pending.pop()
            if face in faces:continue
            faces.add(face);pending_faces.discard(face)
            for edge in face.edges:pending.extend(f for f in edge.link_faces if f not in faces)
        edges={edge for face in faces for edge in face.edges}
        if all(len(edge.link_faces)==2 for edge in edges):closed.append(faces)
        else:
            open_count+=1;open_material_indices.update(face.material_index for face in faces)
    # Recalc handles disconnected closed components independently. One operator
    # call avoids repeatedly scanning a million-face vessel for every railing
    # island; open/nonmanifold sheets are deliberately outside its face set.
    closed_faces=[face for faces in closed for face in faces]
    if closed_faces:bmesh.ops.recalc_face_normals(diagnostic,faces=closed_faces)
    flipped=[face[tag] for face in closed_faces if face.normal.dot(normals[face[tag]])<-.9]
    diagnostic.free()
    if flipped:
        output=bmesh.new();output.from_mesh(mesh);output.faces.ensure_lookup_table()
        assert len(output.faces)==before_faces
        bmesh.ops.reverse_faces(output,faces=[output.faces[index] for index in flipped])
        output.to_mesh(mesh);output.free();mesh.update()
    after=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',after)
    assert np.array_equal(points,after),'Surface orientation must not move/reindex vertices'
    assert before_faces==len(mesh.polygons) and corner_binding(mesh)==before_binding,'Surface orientation changed face/material/UV-corner binding'
    names=sorted({mesh.materials[index].name for index in open_material_indices})
    return dict(policy='closed_shell_winding_and_two_sided_source_sheets_v1',closed_islands=len(closed),open_or_nonmanifold_islands=open_count,
        reversed_closed_shell_faces=len(flipped),two_sided_material_aliases=names,vertices_unchanged=True,faces_unchanged=True,
        material_uv_corner_binding_unchanged=True,corner_binding_sha256=before_binding,
        scope='Diagnostic seam welding only; no output topology/position/UV changes. Closed manifold winding corrected; open/nonmanifold source outside not guessed. Two-sided rendering covers source sheet surfaces,not genuinely missing geometry.')
