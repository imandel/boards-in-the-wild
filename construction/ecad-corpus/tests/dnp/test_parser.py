from ecad_corpus.dnp import parse_eagle_dnp, parse_kicad_dnp


def test_kicad_parses_native_dnp_and_pad_geometry() -> None:
    board = r'''
(kicad_pcb
  (footprint "Package_SO:SOIC-8" (layer "F.Cu") (at 10 20 90)
    (property "Reference" "U1")
    (property "Value" "MUX")
    (property "DNP" "yes")
    (pad "1" smd rect (at -1 0) (size 2 1) (layers "F.Cu")))
  (footprint "Resistor:R_0603" (layer "B.Cu") (at 30 40)
    (property "Reference" "R2") (attr smd dnp)
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "B.Cu")))
  (footprint "Package:DNP-compatible" (layer "F.Cu") (at 50 60)
    (property "Reference" "R3")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu")))
  (footprint "Mechanical:Hole" (layer "F.Cu") (at 0 0)
    (property "Reference" "H1") (attr exclude_from_pos_files)
    (pad "" np_thru_hole circle (at 0 0) (size 2 2) (layers "*.Cu" "*.Mask")))
)
'''
    components = parse_kicad_dnp(board)
    assert [(component.reference, component.side) for component in components] == [
        ("U1", "F"),
        ("R2", "B"),
    ]
    assert components[0].evidence_type == "kicad_property_dnp"
    assert components[1].evidence_type == "kicad_attr_dnp"
    assert components[0].geometry_valid
    assert components[0].pad_count == 1
    assert components[0].bbox_min_x_mm is not None


def test_kicad_preserves_dnp_without_geometry() -> None:
    board = '(kicad_pcb (footprint "Test:NoPads" (layer "F.Cu") (at 1 2) (attr dnp)))'
    component = parse_kicad_dnp(board)[0]
    assert not component.geometry_valid
    assert component.pad_count == 0
    assert component.bbox_min_x_mm is None


def test_eagle_parses_populate_no_and_package_geometry() -> None:
    board = b'''<?xml version="1.0"?>
<eagle><drawing><board>
<libraries><library name="lib"><packages><package name="R0603">
  <smd name="1" x="-0.5" y="0" dx="0.6" dy="0.8" layer="1"/>
  <smd name="2" x="0.5" y="0" dx="0.6" dy="0.8" layer="1"/>
</package></packages></library></libraries>
<elements>
  <element name="R1" library="lib" package="R0603" value="10k" x="10" y="20" populate="no"/>
  <element name="R2" library="lib" package="R0603" value="10k" x="20" y="20"/>
  <element name="R3" library="lib" package="R0603" value="10k" x="30" y="20" rot="MR180" populate="false"/>
</elements></board></drawing></eagle>'''
    components = parse_eagle_dnp(board)
    assert [(component.reference, component.side) for component in components] == [
        ("R1", "F"),
        ("R3", "B"),
    ]
    assert all(component.geometry_valid for component in components)
    assert all(component.pad_count == 2 for component in components)
    assert components[0].evidence_type == "eagle_element_populate_no"
