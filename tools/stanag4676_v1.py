"""STANAG 4676 (NATO ISR Tracking Standard, AEDP-12) track message writer, reconstructed schema and validator.

The official AEDP-12 XML schema is NATO-distributed and not openly downloadable (checked 2026-10-19, see
docs/TRACK_OUTPUTS_V1.md). This module therefore implements the message structure documented by the open-source
LocationTech GeoWave STANAG 4676 encoder/decoder (Apache-2.0; namespace urn:int:nato:stanag4676:0.14,
schemaVersion 0.14): TrackMessage / tracks (TrackEvent) / items (xsi:type TrackPoint, TrackIdentityInformation,
TrackClassificationInformation, TrackManagementInformation, VideoInformation) with GeodeticPosition,
LocalCartesianVelocity and CovarianceMatrixPositionVelocity details and the enumerations of that implementation.

SCHEMA below is the single source of truth: write_xsd() emits it as an XML Schema (validated with the JDK's
javax.xml.validation by tools/XsdValidate.java) and validate() checks a parsed message against the same table
(element order, cardinality, simple types, enumerations), so both validators agree by construction.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

NS = 'urn:int:nato:stanag4676:0.14'
XSI = 'http://www.w3.org/2001/XMLSchema-instance'
SCHEMA_VERSION = '0.14'

ENUMS = {
    'ClassificationLevel': ['TOP_SECRET', 'SECRET', 'CONFIDENTIAL', 'RESTRICTED', 'UNCLASSIFIED'],
    'TrackStatus': ['INITIATING', 'MAINTAINING', 'DROPPING', 'TERMINATED'],
    'ExerciseIndicator': ['OPERATIONAL', 'EXERCISE', 'TEST'],
    'SimulationIndicator': ['REAL', 'SIMULATED', 'SYNTHESIZED'],
    'TrackPointType': ['MEASURED', 'MANUAL_ESTIMATED', 'MANUAL_PREDICTED', 'AUTOMATIC_ESTIMATED', 'AUTOMATIC_PREDICTED'],
    'ObjectClassification': ['WHEELED', 'TRACKED', 'HELICOPTER', 'UAV', 'TRAIN', 'AIRCRAFT', 'AIRCRAFT_STRIKE',
                             'AIRCRAFT_TRANSPORT', 'AIRCRAFT_COMMERCIAL', 'WATERCRAFT', 'WATERCRAFT_GOFAST',
                             'WATERCRAFT_PLEASURE', 'WATERCRAFT_NAVAL', 'WATERCRAFT_CARGO', 'CAR', 'MOTORCYCLE',
                             'TRUCK_PICKUP', 'TRUCK_TRACTOR_TRAILER', 'TRUCK_BOX', 'TRUCK_HUMVEE', 'EMERGENCY_VEHICLE',
                             'DISMOUNT', 'DISMOUNT_COMBATANT', 'DISMOUNT_NONCOMBATANT', 'DISMOUNT_MALE',
                             'DISMOUNT_FEMALE', 'DISMOUNT_GROUP'],
    'Identity': ['UNKNOWN', 'ASSUMED_FRIEND', 'FRIEND', 'NEUTRAL', 'SUSPECT', 'HOSTILE'],
    'TrackEnvironment': ['SURFACE', 'SUBSURFACE', 'LAND', 'AIR', 'SPACE', 'UNKNOWN'],
    'TrackerType': ['MANUAL_TRACKER', 'AUTOMATIC_TRACKER', 'SEMIAUTOMATIC_TRACKER'],
    'SymbolicSpectralRange': ['LWIR', 'MWIR', 'SWIR', 'NIR', 'VIS', 'UV', 'MSI', 'HSI', 'UNKNOWN'],
}

# (element, type, minOccurs, maxOccurs). Types: complex names (keys of SCHEMA) or simple xs types / enum names.
SCHEMA = {
    'Security': [('securityClassification', 'ClassificationLevel', 1, 1), ('securityPolicyName', 'string', 1, 1),
                 ('securityControlSystem', 'string', 0, 1), ('securityDissemination', 'string', 0, 1),
                 ('securityReleasability', 'string', 0, 1)],
    'IDdata': [('stationID', 'string', 1, 1), ('nationality', 'string', 1, 1)],
    'GeodeticPosition': [('latitude', 'Latitude', 1, 1), ('longitude', 'Longitude', 1, 1), ('elevation', 'decimal', 0, 1)],
    'LocalCartesianVelocity': [('velx', 'decimal', 1, 1), ('vely', 'decimal', 1, 1), ('velz', 'decimal', 1, 1)],
    'LocalCartesianAcceleration': [('accx', 'decimal', 1, 1), ('accy', 'decimal', 1, 1), ('accz', 'decimal', 1, 1)],
    'CovarianceMatrixPositionVelocity': [(n, 'decimal', 1 if n in ('covPosxPosx', 'covPosyPosy') else 0, 1) for n in (
        'covPosxPosx', 'covPosyPosy', 'covPoszPosz', 'covPosxPosy', 'covPosxPosz', 'covPosyPosz', 'covVelxVelx',
        'covVelyVely', 'covVelzVelz', 'covPosxVelx', 'covPosxVely', 'covPosxVelz', 'covPosyVelx', 'covPosyVely',
        'covPosyVelz', 'covPoszVelx', 'covPoszVely', 'covPoszVelz', 'covVelxVely', 'covVelxVelz', 'covVelyVelz')],
    'PolygonArea': [('areaBoundaryPoints', 'GeodeticPosition', 3, None)],
    'TrackPointDetail': [('pointDetailPosition', 'GeodeticPosition', 1, 1),
                         ('pointDetailVelocity', 'LocalCartesianVelocity', 0, 1),
                         ('pointDetailAcceleration', 'LocalCartesianAcceleration', 0, 1),
                         ('pointDetailCovarianceMatrix', 'CovarianceMatrixPositionVelocity', 0, 1)],
    'ClassificationCredibility': [('valueConfidence', 'Percent', 1, 1), ('sourceReliability', 'Percent', 1, 1)],
    '_item_head': [('trackItemUUID', 'UUID', 1, 1), ('trackItemSecurity', 'Security', 1, 1),
                   ('trackItemTime', 'Time', 1, 1), ('trackItemSource', 'string', 0, 1),
                   ('trackItemComment', 'string', 0, 1)],
    'TrackPoint': [('trackPointPosition', 'GeodeticPosition', 1, 1), ('trackPointSpeed', 'decimal', 0, 1),
                   ('trackPointCourse', 'Course', 0, 1), ('trackPointType', 'TrackPointType', 0, 1),
                   ('trackPointObjectMask', 'PolygonArea', 0, 1), ('TrackPointDetail', 'TrackPointDetail', 0, 1)],
    'TrackIdentityInformation': [('identity', 'Identity', 1, 1)],
    'TrackClassificationInformation': [('classification', 'ObjectClassification', 1, 1),
                                       ('classificationCredibility', 'ClassificationCredibility', 0, 1),
                                       ('numObjects', 'nonNegativeInteger', 0, 1)],
    'TrackManagementInformation': [('trackProductionArea', 'PolygonArea', 0, 1), ('trackSource', 'string', 0, 1),
                                   ('trackEnvironment', 'TrackEnvironment', 0, 1), ('trackQuality', 'Quality', 0, 1),
                                   ('trackerID', 'IDdata', 0, 1), ('trackerType', 'TrackerType', 0, 1),
                                   ('alertIndicator', 'boolean', 0, 1)],
    'VideoInformation': [('band', 'SymbolicSpectralRange', 0, 1), ('imageReference', 'string', 0, 1),
                         ('frameNumber', 'nonNegativeInteger', 0, 1), ('pixelRow', 'nonNegativeInteger', 0, 1),
                         ('pixelColumn', 'nonNegativeInteger', 0, 1)],
    'TrackEvent': [('trackUUID', 'UUID', 1, 1), ('trackNumber', 'string', 1, 1), ('trackStatus', 'TrackStatus', 0, 1),
                   ('trackSecurity', 'Security', 1, 1), ('trackComment', 'string', 0, 1), ('missionID', 'string', 0, 1),
                   ('exerciseIndicator', 'ExerciseIndicator', 1, 1), ('simulationIndicator', 'SimulationIndicator', 1, 1),
                   ('items', 'TrackItem', 1, None)],
    'TrackMessage': [('stanagVersion', 'string', 1, 1), ('messageSecurity', 'Security', 1, 1),
                     ('msgCreatedTime', 'Time', 1, 1), ('senderId', 'IDdata', 1, 1), ('tracks', 'TrackEvent', 0, None)],
}
ITEM_TYPES = ['TrackPoint', 'TrackIdentityInformation', 'TrackClassificationInformation', 'TrackManagementInformation',
              'VideoInformation']
SIMPLE = {
    'string': None, 'decimal': r'^-?\d+(\.\d+)?([eE][-+]?\d+)?$', 'nonNegativeInteger': r'^\d+$',
    'boolean': r'^(true|false|0|1)$',
    'UUID': r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
    'Time': r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$',
}
RANGES = {'Latitude': (-90, 90), 'Longitude': (-180, 180), 'Course': (0, 360), 'Percent': (0, 100), 'Quality': (0, 15)}


# ------------------------------------------------------------------------------------------------ writer
def _fmt(v):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, float):
        return ('%.9f' % v).rstrip('0').rstrip('.') if abs(v) < 1e6 else '%.6e' % v
    return escape(str(v))


class Writer:
    """Streaming writer (tracks can hold tens of thousands of points)."""

    def __init__(self, fh, indent=' '):
        self.fh, self.ind, self.depth = fh, indent, 0

    def open(self, name, attrs=''):
        self.fh.write('%s<%s%s>\n' % (self.ind * self.depth, name, attrs))
        self.depth += 1

    def close(self, name):
        self.depth -= 1
        self.fh.write('%s</%s>\n' % (self.ind * self.depth, name))

    def leaf(self, name, value):
        if value is None:
            return
        self.fh.write('%s<%s>%s</%s>\n' % (self.ind * self.depth, name, _fmt(value), name))

    def security(self, name, sec):
        self.open(name)
        self.leaf('securityClassification', sec.get('classification', 'UNCLASSIFIED'))
        self.leaf('securityPolicyName', sec.get('policy', 'NATO'))
        for k in ('control_system', 'dissemination', 'releasability'):
            self.leaf('security' + ''.join(p.title() for p in k.split('_')), sec.get(k))
        self.close(name)

    def position(self, name, lat, lon, elev, xsi_type=None):
        self.open(name, ' xsi:type="GeodeticPosition"' if xsi_type else '')
        self.leaf('latitude', round(lat, 9))
        self.leaf('longitude', round(lon, 9))
        self.leaf('elevation', None if elev is None else round(elev, 3))
        self.close(name)

    def area(self, name, ring):
        self.open(name, ' xsi:type="PolygonArea"')
        for lat, lon, elev in ring:
            self.position('areaBoundaryPoints', lat, lon, elev, xsi_type=True)
        self.close(name)

    def item_head(self, item, sec):
        self.leaf('trackItemUUID', item['uuid'])
        self.security('trackItemSecurity', sec)
        self.leaf('trackItemTime', item['time'])
        self.leaf('trackItemSource', item.get('source'))
        self.leaf('trackItemComment', item.get('comment'))

    def point(self, p, sec):
        self.open('items', ' xsi:type="TrackPoint"')
        self.item_head(p, sec)
        self.position('trackPointPosition', p['lat'], p['lon'], p['elev'])
        self.leaf('trackPointSpeed', None if p.get('speed') is None else round(p['speed'], 3))
        self.leaf('trackPointCourse', None if p.get('course') is None else round(p['course'] % 360.0, 3))
        self.leaf('trackPointType', p.get('type'))
        self.open('TrackPointDetail')
        self.position('pointDetailPosition', p['lat'], p['lon'], p['elev'], xsi_type=True)
        if p.get('vel') is not None:
            self.open('pointDetailVelocity', ' xsi:type="LocalCartesianVelocity"')
            for k, v in zip(('velx', 'vely', 'velz'), p['vel']):
                self.leaf(k, round(v, 4))
            self.close('pointDetailVelocity')
        if p.get('cov') is not None:
            self.open('pointDetailCovarianceMatrix', ' xsi:type="CovarianceMatrixPositionVelocity"')
            for k, _, _, _ in SCHEMA['CovarianceMatrixPositionVelocity']:
                if k in p['cov']:
                    self.leaf(k, float('%.6g' % p['cov'][k]))
            self.close('pointDetailCovarianceMatrix')
        self.close('TrackPointDetail')
        self.close('items')

    def generic_item(self, xsi_type, item, fields, sec):
        self.open('items', ' xsi:type="%s"' % xsi_type)
        self.item_head(item, sec)
        for name, value in fields:
            if isinstance(value, dict) and value.get('_area') is not None:
                self.area(name, value['_area'])
            elif isinstance(value, dict) and value.get('_children') is not None:
                self.open(name)
                for k, v in value['_children']:
                    self.leaf(k, v)
                self.close(name)
            else:
                self.leaf(name, value)
        self.close('items')


def write_message(path, header, tracks):
    """header: created, station, nationality, security; tracks: iterable of dicts (see track_export_v1.py)."""
    sec = header['security']
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        w = Writer(fh)
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        fh.write('<!-- %s -->\n' % escape(header['comment']).replace('--', '-'))
        w.open('TrackMessage', ' xmlns="%s" xmlns:xsi="%s" schemaVersion="%s"' % (NS, XSI, SCHEMA_VERSION))
        w.leaf('stanagVersion', '1.0')
        w.security('messageSecurity', sec)
        w.leaf('msgCreatedTime', header['created'])
        w.open('senderId')
        w.leaf('stationID', header['station'])
        w.leaf('nationality', header['nationality'])
        w.close('senderId')
        n = 0
        for t in tracks:
            n += 1
            w.open('tracks')
            w.leaf('trackUUID', t['uuid'])
            w.leaf('trackNumber', t['number'])
            w.leaf('trackStatus', t['status'])
            w.security('trackSecurity', sec)
            w.leaf('trackComment', t.get('comment'))
            w.leaf('missionID', header.get('mission'))
            w.leaf('exerciseIndicator', header['exercise'])
            w.leaf('simulationIndicator', header['simulation'])
            for p in t['points']:
                w.point(p, sec)
            for xsi_type, item, fields in t.get('items', []):
                w.generic_item(xsi_type, item, fields, sec)
            w.close('tracks')
        w.close('TrackMessage')
    return n


# ------------------------------------------------------------------------------------------------- XSD
def write_xsd(path):
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<!-- RECONSTRUCTED STANAG 4676 schema (TruthTracks). NOT the official NATO AEDP-12 XSD, which is not openly',
         '     available. Structure, element names, namespace and enumerations follow the open-source LocationTech',
         '     GeoWave STANAG 4676 encoder/decoder (Apache-2.0). Generated by tools/stanag4676_v1.py from SCHEMA. -->',
         '<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns="%s" targetNamespace="%s" '
         'elementFormDefault="qualified">' % (NS, NS)]

    def occurs(lo, hi):
        return ' minOccurs="%d" maxOccurs="%s"' % (lo, 'unbounded' if hi is None else hi)

    def typ(t):
        return {'string': 'xs:string', 'decimal': 'xs:double', 'nonNegativeInteger': 'xs:nonNegativeInteger',
                'boolean': 'xs:boolean'}.get(t, t)
    for name, values in ENUMS.items():
        L.append('<xs:simpleType name="%s"><xs:restriction base="xs:string">%s</xs:restriction></xs:simpleType>' % (
            name, ''.join('<xs:enumeration value="%s"/>' % v for v in values)))
    for name, (lo, hi) in RANGES.items():
        L.append('<xs:simpleType name="%s"><xs:restriction base="xs:double"><xs:minInclusive value="%s"/>'
                 '<xs:maxInclusive value="%s"/></xs:restriction></xs:simpleType>' % (name, lo, hi))
    L.append('<xs:simpleType name="UUID"><xs:restriction base="xs:string"><xs:pattern value="%s"/></xs:restriction>'
             '</xs:simpleType>' % SIMPLE['UUID'][1:-1])
    L.append('<xs:simpleType name="Time"><xs:restriction base="xs:dateTime"><xs:pattern value=".*Z"/></xs:restriction>'
             '</xs:simpleType>')
    seq = lambda rows: ''.join('<xs:element name="%s" type="%s"%s/>' % (n, typ(t), occurs(lo, hi)) for n, t, lo, hi in rows)
    for name, rows in SCHEMA.items():
        if name.startswith('_') or name in ITEM_TYPES:
            continue
        L.append('<xs:complexType name="%s"><xs:sequence>%s</xs:sequence></xs:complexType>' % (name, seq(rows)))
    L.append('<xs:complexType name="TrackItem" abstract="true"><xs:sequence>%s</xs:sequence></xs:complexType>' %
             seq(SCHEMA['_item_head']))
    for name in ITEM_TYPES:
        L.append('<xs:complexType name="%s"><xs:complexContent><xs:extension base="TrackItem"><xs:sequence>%s'
                 '</xs:sequence></xs:extension></xs:complexContent></xs:complexType>' % (name, seq(SCHEMA[name])))
    # Polymorphic positions/velocities: allow xsi:type on the concrete types used.
    L.append('<xs:element name="TrackMessage"><xs:complexType><xs:complexContent><xs:extension base="TrackMessageBody">'
             '<xs:attribute name="schemaVersion" type="xs:string" use="required"/></xs:extension></xs:complexContent>'
             '</xs:complexType></xs:element>')
    L.append('</xs:schema>')
    text = '\n'.join(L).replace('<xs:complexType name="TrackMessage">', '<xs:complexType name="TrackMessageBody">')
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(text + '\n')


# ---------------------------------------------------------------------------------------------- validator
def _local(tag):
    return tag.split('}', 1)[1] if tag.startswith('{') else tag


def validate(path, max_errors=50):
    """Validate a message against SCHEMA. Returns (ok, errors, stats)."""
    errors, stats = [], {'tracks': 0, 'items': {}, 'elements': 0}

    def err(msg):
        if len(errors) < max_errors:
            errors.append(msg)

    def check_simple(t, text, where):
        text = (text or '').strip()
        if t in ENUMS:
            if text not in ENUMS[t]:
                err('%s: %r not in %s' % (where, text, t))
        elif t in RANGES:
            try:
                v = float(text)
                lo, hi = RANGES[t]
                if not lo <= v <= hi:
                    err('%s: %s outside [%s, %s]' % (where, text, lo, hi))
            except ValueError:
                err('%s: %r is not a number' % (where, text))
        elif SIMPLE.get(t) and not re.match(SIMPLE[t], text):
            err('%s: %r is not %s' % (where, text, t))

    def check(elem, t, where):
        stats['elements'] += 1
        if t not in SCHEMA and t != 'TrackItem':
            if len(elem):
                err('%s: simple element has children' % where)
            check_simple(t, elem.text, where)
            return
        rows = SCHEMA.get(t)
        if t == 'TrackItem':
            xt = elem.get('{%s}type' % XSI)
            if xt not in ITEM_TYPES:
                err('%s: unknown item xsi:type %r' % (where, xt))
                return
            stats['items'][xt] = stats['items'].get(xt, 0) + 1
            rows = SCHEMA['_item_head'] + SCHEMA[xt]
        kids = list(elem)
        for k in kids:
            if not k.tag.startswith('{%s}' % NS):
                err('%s: child %s outside namespace' % (where, k.tag))
        i = 0
        for name, ct, lo, hi in rows:
            n = 0
            while i < len(kids) and _local(kids[i].tag) == name:
                check(kids[i], ct, where + '/' + name)
                i += 1
                n += 1
            if n < lo or (hi is not None and n > hi):
                err('%s/%s: occurs %d, expected %d..%s' % (where, name, n, lo, hi or 'unbounded'))
        if i < len(kids):
            err('%s: unexpected element %s' % (where, _local(kids[i].tag)))

    root = ET.parse(path).getroot()
    if root.tag != '{%s}TrackMessage' % NS:
        err('root is %s' % root.tag)
    elif root.get('schemaVersion') != SCHEMA_VERSION:
        err('schemaVersion %r' % root.get('schemaVersion'))
    else:
        check(root, 'TrackMessage', 'TrackMessage')
        stats['tracks'] = len(root.findall('{%s}tracks' % NS))
    return not errors, errors, stats


def read_points(path):
    """Parse TrackPoints back: {trackNumber: [(time, lat, lon, elev, speed, course)]} (round-trip checks)."""
    out, q = {}, '{%s}' % NS
    for _, el in ET.iterparse(path):
        if el.tag == q + 'tracks':
            num = el.findtext(q + 'trackNumber')
            pts = []
            for it in el.findall(q + 'items'):
                if it.get('{%s}type' % XSI) != 'TrackPoint':
                    continue
                pos = it.find(q + 'trackPointPosition')
                pts.append((it.findtext(q + 'trackItemTime'), float(pos.findtext(q + 'latitude')),
                            float(pos.findtext(q + 'longitude')), float(pos.findtext(q + 'elevation') or 'nan'),
                            float(it.findtext(q + 'trackPointSpeed') or 'nan'),
                            float(it.findtext(q + 'trackPointCourse') or 'nan')))
            out[num] = pts
            el.clear()
    return out
