"""Path tools. Import them with `from cenir.path import PathList, ...`

  PathList        a list of paths, used like ONE path, with regex search: gdir(), gfile()   (help(PathList))
  SearchWarning   warning of gdir() / gfile()                                              (help(SearchWarning))
  Item            type of an item of a PathList: a Path, or a group (PathList)
"""

from .pathlist       import PathList, Item
from .search_warning import SearchWarning

__all__ = ["PathList", "Item",
           "SearchWarning"]  # public API
