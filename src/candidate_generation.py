# -*- coding: utf-8 -*-
"""
Classes pour la génération de candidats same_house
"""
import pandas as pd
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
import itertools
import hashlib
import re

from .base import StepProcessor, DataSaver
from .config import ProjectConfig
from .data_preparation import MetadataExtractor


class CandidateGenerator(StepProcessor):
    """Génère des candidats same_house"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="CandidateGeneration")
        self.metadata_extractor = MetadataExtractor(config)
    
    def generate_candidates(
        self,
        all_listings: Dict[str, Dict],
        existing_pairs: Set[Tuple[str, str]],
        max_candidates: int = 500,
        strategy: str = "enhanced"
    ) -> List[Tuple[str, str, Dict]]:
        """Génère des candidats same_house"""
        self.logger.info(f"Generating candidates (strategy: {strategy}, max: {max_candidates})")
        
        if strategy == "enhanced":
            return self._generate_enhanced_candidates(all_listings, existing_pairs, max_candidates)
        elif strategy == "exact":
            return self._generate_exact_candidates(all_listings, existing_pairs, max_candidates)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _generate_enhanced_candidates(
        self,
        all_listings: Dict[str, Dict],
        existing_pairs: Set[Tuple[str, str]],
        max_candidates: int
    ) -> List[Tuple[str, str, Dict]]:
        """Génère des candidats avec logique améliorée (3 stratégies)"""
        # Normaliser existing_pairs
        normalized_existing = set()
        for id_a, id_b in existing_pairs:
            if id_a > id_b:
                normalized_existing.add((id_b, id_a))
            else:
                normalized_existing.add((id_a, id_b))
        
        # Grouper par différentes clés d'adresse
        by_address_hash = defaultdict(list)
        by_street_number = defaultdict(list)
        by_neighborhood = defaultdict(list)
        
        for listing_id, listing_data in all_listings.items():
            address_hash = str(listing_data.get('address_hash', '')).strip().lower() if listing_data.get('address_hash') else None
            street = listing_data.get('street')
            postal_code = listing_data.get('postal_code')
            city = listing_data.get('city')
            price = listing_data.get('price')
            sqm = listing_data.get('sqm')
            
            if not price or price <= 0 or not sqm or sqm <= 0:
                continue
            
            components = self._normalize_address_components(street, postal_code, city)
            
            listing_info = {
                'listing_id': listing_id,
                'price': float(price),
                'sqm': float(sqm),
                'rooms': int(listing_data.get('rooms')) if listing_data.get('rooms') else None,
                'floor': int(listing_data.get('floor')) if listing_data.get('floor') is not None else None,
                'source': listing_data.get('source'),
                'address_hash': address_hash,
                'components': components
            }
            
            if address_hash:
                by_address_hash[address_hash].append(listing_info)
            
            key_street_number = self._create_address_key(components, include_number=True, include_neighborhood=False)
            if key_street_number:
                by_street_number[key_street_number].append(listing_info)
            
            key_neighborhood = self._create_address_key(components, include_number=False, include_neighborhood=True)
            if key_neighborhood:
                by_neighborhood[key_neighborhood].append(listing_info)
        
        candidates = []
        seen_pairs = set()
        used_listings = defaultdict(int)
        MAX_LISTING_USAGE = 2
        
        # Stratégie 1: address_hash exact
        candidates.extend(self._strategy_address_hash(
            by_address_hash, normalized_existing, seen_pairs, used_listings, MAX_LISTING_USAGE, max_candidates
        ))
        
        if len(candidates) >= max_candidates:
            return candidates[:max_candidates]
        
        # Stratégie 2: street + number + postal
        candidates.extend(self._strategy_street_number(
            by_street_number, normalized_existing, seen_pairs, used_listings, MAX_LISTING_USAGE, max_candidates - len(candidates)
        ))
        
        if len(candidates) >= max_candidates:
            return candidates[:max_candidates]
        
        # Stratégie 3: neighborhood + street
        candidates.extend(self._strategy_neighborhood(
            by_neighborhood, normalized_existing, seen_pairs, used_listings, MAX_LISTING_USAGE, max_candidates - len(candidates)
        ))
        
        return candidates[:max_candidates]
    
    def _generate_exact_candidates(
        self,
        all_listings: Dict[str, Dict],
        existing_pairs: Set[Tuple[str, str]],
        max_candidates: int
    ) -> List[Tuple[str, str, Dict]]:
        """Génère des candidats avec matching exact"""
        normalized_existing = set()
        for id_a, id_b in existing_pairs:
            if id_a > id_b:
                normalized_existing.add((id_b, id_a))
            else:
                normalized_existing.add((id_a, id_b))
        
        by_address_hash = defaultdict(list)
        
        for listing_id, listing_data in all_listings.items():
            address_hash = str(listing_data.get('address_hash', '')).strip().lower() if listing_data.get('address_hash') else None
            price = listing_data.get('price')
            sqm = listing_data.get('sqm')
            rooms = listing_data.get('rooms')
            floor = listing_data.get('floor')
            
            if not price or price <= 0 or not sqm or sqm <= 0 or not address_hash:
                continue
            
            listing_info = {
                'listing_id': listing_id,
                'price': float(price),
                'sqm': float(sqm),
                'rooms': int(rooms) if rooms else None,
                'floor': int(floor) if floor is not None else None,
                'source': listing_data.get('source'),
                'url': listing_data.get('url')
            }
            
            by_address_hash[address_hash].append(listing_info)
        
        candidates = []
        seen_pairs = set()
        used_listings = set()
        
        for address_hash, listings in by_address_hash.items():
            if len(listings) < 2:
                continue
            
            for listing_a, listing_b in itertools.combinations(listings, 2):
                id_a, id_b = listing_a['listing_id'], listing_b['listing_id']
                if id_a > id_b:
                    normalized_pair = (id_b, id_a)
                    listing_a, listing_b = listing_b, listing_a
                    id_a, id_b = id_b, id_a
                else:
                    normalized_pair = (id_a, id_b)
                
                if normalized_pair in normalized_existing or normalized_pair in seen_pairs:
                    continue
                
                if id_a in used_listings or id_b in used_listings:
                    continue
                
                # Critères exacts
                if listing_a['price'] != listing_b['price']:
                    continue
                if listing_a['sqm'] != listing_b['sqm']:
                    continue
                if listing_a['rooms'] is not None and listing_b['rooms'] is not None:
                    if listing_a['rooms'] != listing_b['rooms']:
                        continue
                
                # Floor différent obligatoire
                if listing_a['floor'] is None or listing_b['floor'] is None:
                    continue
                if listing_a['floor'] == listing_b['floor']:
                    continue
                
                # Filtrer les duplicates
                if listing_a['url'] and listing_b['url'] and listing_a['url'] == listing_b['url']:
                    continue
                
                candidates.append((
                    id_a, id_b,
                    {
                        'strategy': 'exact_match',
                        'address_hash': address_hash,
                        'price': listing_a['price'],
                        'sqm': listing_a['sqm'],
                        'rooms': listing_a['rooms'],
                        'floor_a': listing_a['floor'],
                        'floor_b': listing_b['floor'],
                        'matching_criteria': 'exact_address_price_sqm_rooms_different_floor'
                    }
                ))
                
                used_listings.add(id_a)
                used_listings.add(id_b)
                seen_pairs.add(normalized_pair)
                
                if len(candidates) >= max_candidates:
                    break
            
            if len(candidates) >= max_candidates:
                break
        
        return candidates
    
    def _strategy_address_hash(self, by_address_hash, existing_pairs, seen_pairs, used_listings, max_usage, max_candidates):
        """Stratégie 1: address_hash exact"""
        candidates = []
        for address_hash, listings in by_address_hash.items():
            if len(listings) < 2:
                continue
            
            for listing_a, listing_b in itertools.combinations(listings, 2):
                id_a, id_b = listing_a['listing_id'], listing_b['listing_id']
                if id_a > id_b:
                    normalized_pair = (id_b, id_a)
                    listing_a, listing_b = listing_b, listing_a
                    id_a, id_b = id_b, id_a
                else:
                    normalized_pair = (id_a, id_b)
                
                if normalized_pair in existing_pairs or normalized_pair in seen_pairs:
                    continue
                if used_listings[id_a] >= max_usage or used_listings[id_b] >= max_usage:
                    continue
                
                price_diff_pct = abs(listing_a['price'] - listing_b['price']) / max(listing_a['price'], listing_b['price'])
                sqm_diff_pct = abs(listing_a['sqm'] - listing_b['sqm']) / max(listing_a['sqm'], listing_b['sqm'])
                
                if price_diff_pct > 0.05 or sqm_diff_pct > 0.05:
                    continue
                
                if listing_a['floor'] is not None and listing_b['floor'] is not None:
                    if listing_a['floor'] == listing_b['floor']:
                        if listing_a['source'] == listing_b['source']:
                            continue
                
                candidates.append((
                    id_a, id_b,
                    {
                        'strategy': 'address_hash_exact',
                        'address_hash': address_hash,
                        'price': (listing_a['price'] + listing_b['price']) / 2,
                        'sqm': (listing_a['sqm'] + listing_b['sqm']) / 2,
                        'floor_a': listing_a['floor'],
                        'floor_b': listing_b['floor'],
                        'matching_criteria': 'same_address_hash_similar_price_sqm'
                    }
                ))
                
                used_listings[id_a] += 1
                used_listings[id_b] += 1
                seen_pairs.add(normalized_pair)
                
                if len(candidates) >= max_candidates:
                    break
            
            if len(candidates) >= max_candidates:
                break
        
        return candidates
    
    def _strategy_street_number(self, by_street_number, existing_pairs, seen_pairs, used_listings, max_usage, max_candidates):
        """Stratégie 2: street + number + postal"""
        candidates = []
        for key, listings in by_street_number.items():
            if len(listings) < 2:
                continue
            
            for listing_a, listing_b in itertools.combinations(listings, 2):
                id_a, id_b = listing_a['listing_id'], listing_b['listing_id']
                if id_a > id_b:
                    normalized_pair = (id_b, id_a)
                    listing_a, listing_b = listing_b, listing_a
                    id_a, id_b = id_b, id_a
                else:
                    normalized_pair = (id_a, id_b)
                
                if normalized_pair in existing_pairs or normalized_pair in seen_pairs:
                    continue
                if used_listings[id_a] >= max_usage or used_listings[id_b] >= max_usage:
                    continue
                
                price_diff_pct = abs(listing_a['price'] - listing_b['price']) / max(listing_a['price'], listing_b['price'])
                sqm_diff_pct = abs(listing_a['sqm'] - listing_b['sqm']) / max(listing_a['sqm'], listing_b['sqm'])
                
                if price_diff_pct > 0.10 or sqm_diff_pct > 0.10:
                    continue
                
                if listing_a['floor'] is not None and listing_b['floor'] is not None:
                    if listing_a['floor'] == listing_b['floor']:
                        continue
                
                candidates.append((
                    id_a, id_b,
                    {
                        'strategy': 'street_number_building',
                        'address_key': key,
                        'price': (listing_a['price'] + listing_b['price']) / 2,
                        'sqm': (listing_a['sqm'] + listing_b['sqm']) / 2,
                        'floor_a': listing_a['floor'],
                        'floor_b': listing_b['floor'],
                        'matching_criteria': 'same_street_number_postal_similar_price_sqm'
                    }
                ))
                
                used_listings[id_a] += 1
                used_listings[id_b] += 1
                seen_pairs.add(normalized_pair)
                
                if len(candidates) >= max_candidates:
                    break
            
            if len(candidates) >= max_candidates:
                break
        
        return candidates
    
    def _strategy_neighborhood(self, by_neighborhood, existing_pairs, seen_pairs, used_listings, max_usage, max_candidates):
        """Stratégie 3: neighborhood + street"""
        candidates = []
        for key, listings in by_neighborhood.items():
            if len(listings) < 2:
                continue
            
            for listing_a, listing_b in itertools.combinations(listings, 2):
                id_a, id_b = listing_a['listing_id'], listing_b['listing_id']
                if id_a > id_b:
                    normalized_pair = (id_b, id_a)
                    listing_a, listing_b = listing_b, listing_a
                    id_a, id_b = id_b, id_a
                else:
                    normalized_pair = (id_a, id_b)
                
                if normalized_pair in existing_pairs or normalized_pair in seen_pairs:
                    continue
                if used_listings[id_a] >= max_usage or used_listings[id_b] >= max_usage:
                    continue
                
                price_diff_pct = abs(listing_a['price'] - listing_b['price']) / max(listing_a['price'], listing_b['price'])
                sqm_diff_pct = abs(listing_a['sqm'] - listing_b['sqm']) / max(listing_a['sqm'], listing_b['sqm'])
                
                if price_diff_pct > 0.15 or sqm_diff_pct > 0.15:
                    continue
                
                if listing_a['floor'] is not None and listing_b['floor'] is not None:
                    if listing_a['floor'] == listing_b['floor']:
                        continue
                
                candidates.append((
                    id_a, id_b,
                    {
                        'strategy': 'neighborhood_area',
                        'address_key': key,
                        'price': (listing_a['price'] + listing_b['price']) / 2,
                        'sqm': (listing_a['sqm'] + listing_b['sqm']) / 2,
                        'floor_a': listing_a['floor'],
                        'floor_b': listing_b['floor'],
                        'matching_criteria': 'same_neighborhood_street_similar_price_sqm'
                    }
                ))
                
                used_listings[id_a] += 1
                used_listings[id_b] += 1
                seen_pairs.add(normalized_pair)
                
                if len(candidates) >= max_candidates:
                    break
            
            if len(candidates) >= max_candidates:
                break
        
        return candidates
    
    def _normalize_address_components(self, street: Optional[str], postal_code: Optional[str], city: Optional[str]) -> Dict:
        """Normalise les composants d'adresse"""
        street_base = None
        street_number = None
        
        if street:
            street = str(street).strip()
            street_number = self._extract_street_number(street)
            if street_number:
                street_base = re.sub(r'\s*\d+[a-z]?\s*$', '', street, flags=re.IGNORECASE).strip()
            else:
                street_base = street
        
        neighborhood = self._extract_neighborhood(city, street, postal_code)
        
        return {
            'street_base': street_base.lower() if street_base else None,
            'street_number': street_number,
            'neighborhood': neighborhood.lower() if neighborhood else None,
            'postal_code': str(postal_code).strip() if postal_code else None,
            'city': str(city).strip().lower() if city else None
        }
    
    def _extract_street_number(self, street: Optional[str]) -> Optional[str]:
        """Extrait le numéro de rue"""
        if not street:
            return None
        match = re.search(r'\b(\d+[a-z]?)\s*$', str(street), re.IGNORECASE)
        return match.group(1).strip() if match else None
    
    def _extract_neighborhood(self, city: Optional[str], street: Optional[str], postal_code: Optional[str]) -> Optional[str]:
        """Extrait le quartier"""
        if not city:
            return None
        city = str(city).strip()
        if 'berlin' in city.lower():
            parts = city.split()
            if len(parts) > 1:
                return ' '.join(parts[1:]).strip()
        return None
    
    def _create_address_key(self, components: Dict, include_number: bool = False, include_neighborhood: bool = False) -> Optional[str]:
        """Crée une clé d'adresse normalisée"""
        parts = []
        if components['street_base']:
            parts.append(components['street_base'])
        if include_number and components['street_number']:
            parts.append(components['street_number'])
        if components['postal_code']:
            parts.append(components['postal_code'])
        if include_neighborhood and components['neighborhood']:
            parts.append(components['neighborhood'])
        elif components['city']:
            parts.append(components['city'])
        return "|".join(parts) if parts else None
    
    def process(self, all_listings: Dict[str, Dict], existing_pairs: Set[Tuple[str, str]], max_candidates: int = 500, strategy: str = "enhanced") -> List[Tuple[str, str, Dict]]:
        """Process principal"""
        return self.generate_candidates(all_listings, existing_pairs, max_candidates, strategy)


class CandidateCSVExporter(DataSaver):
    """Exporte les candidats vers CSV"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="CandidateCSVExport")
        self.metadata_extractor = MetadataExtractor(config)
    
    def export_to_csv(
        self,
        candidates: List[Tuple[str, str, Dict]],
        output_file: str
    ) -> bool:
        """Exporte les candidats vers CSV"""
        self.logger.info(f"Exporting {len(candidates)} candidates to {output_file}")
        
        rows = []
        for listing_id_a, listing_id_b, metadata in candidates:
            meta_a = self.metadata_extractor.extract_metadata(listing_id_a)
            meta_b = self.metadata_extractor.extract_metadata(listing_id_b)
            
            url_a = meta_a.get('url') or ''
            url_b = meta_b.get('url') or ''
            
            row = {
                'listing_id_a': listing_id_a,
                'listing_id_b': listing_id_b,
                'is_duplicate': '',
                'is_same_building_but_no_duplicate': '',
                'url_a': url_a,
                'url_b': url_b,
                'strategy': metadata.get('strategy', ''),
                'matching_criteria': metadata.get('matching_criteria', '')
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False, sep=';', encoding='utf-8')
        
        self.logger.info(f"Exported {len(rows)} candidates to {output_file}")
        return True
    
    def _save_data(self, data: Any, destination: str, **kwargs) -> bool:
        """Implémentation de la sauvegarde"""
        if isinstance(data, list):
            return self.export_to_csv(data, destination)
        return False

